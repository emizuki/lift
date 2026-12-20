"""OSOR-FLUX-Fill Phase II. Stream one frozen transformer block at a time on Apple Silicon."""
import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn

from engines import WEIGHTS, DEVICE, autoencoder, decode, fuse

DTYPE = torch.bfloat16


@torch.inference_mode()
def cache_prompt(root):
    from transformers import CLIPTextModel, CLIPTokenizer, T5EncoderModel, T5Tokenizer
    prompt = 'Remove the instance of object'
    def encode(tokenizer, encoder, suffix, length):
        tok = tokenizer.from_pretrained(root / ('tokenizer' + suffix), local_files_only=True)
        tokens = tok([prompt], padding='max_length', max_length=length, truncation=True, return_tensors='pt')
        model = encoder.from_pretrained(root / ('text_encoder' + suffix), torch_dtype=DTYPE,
                                        low_cpu_mem_usage=True, local_files_only=True).to(DEVICE).eval()
        return model(tokens.input_ids.to(DEVICE))
    pooled = encode(CLIPTokenizer, CLIPTextModel, '', 77).pooler_output.cpu().contiguous()
    sequence = encode(T5Tokenizer, T5EncoderModel, '_2', 512).last_hidden_state.cpu().contiguous()
    if not (torch.isfinite(pooled).all() and torch.isfinite(sequence).all()):
        raise ArithmeticError('Non-finite FLUX text embeddings')
    # Cancellation can kill this process mid-write. Only publish a complete cache.
    with NamedTemporaryFile(dir=root, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        save_file({'sequence': sequence, 'pooled': pooled}, temporary)
        temporary.replace(root / 'prompt.safetensors')
    finally:
        temporary.unlink(missing_ok=True)


def block_weights(layer, prefix, index, adapter):
    # Scope memory maps to one layer. No full 24 GB copy in CPU or Metal allocations.
    result = {}
    with ExitStack() as stack:
        shards = {}
        for name in layer.state_dict():
            key = prefix + name
            if key in adapter:
                result[name] = adapter[key].to(DEVICE, DTYPE)
                continue
            file = index[key]
            if file not in shards:
                shards[file] = stack.enter_context(safe_open(file, framework='pt'))
            weight = shards[file].get_tensor(key).to(DEVICE, DTYPE)
            stem = key.removesuffix('.weight')
            down = adapter.get(stem + '.lora_A.default.weight')
            if down is not None:
                up = adapter[stem + '.lora_B.default.weight']
                weight = fuse(weight, down.to(DEVICE), up.to(DEVICE)).to(DTYPE)
            result[name] = weight
    return result


class StreamBlock(nn.Module):
    def __init__(self, layer, prefix, index, adapter):
        super().__init__()
        self.layer, self.prefix = layer, prefix
        self.index, self.adapter = index, adapter

    def forward(self, *args, **kwargs):
        weights = block_weights(self.layer, self.prefix, self.index, self.adapter)
        output = torch.func.functional_call(self.layer, weights, args, kwargs, strict=True)
        # Bound outstanding Metal commands so the previous block can actually be freed.
        torch.mps.synchronize()
        return output


def transformer(weights):
    from diffusers import FluxTransformer2DModel
    dit = weights / 'flux/transformer'
    with torch.device('meta'):
        net = FluxTransformer2DModel.from_config(json.loads((dit / 'config.json').read_text()), out_channels=68)
    files = json.loads((dit / 'diffusion_pytorch_model.safetensors.index.json').read_text())['weight_map']
    index = {key: dit / file for key, file in files.items()}
    params = torch.load(weights / 'flux_phase2.pth', map_location='cpu', weights_only=True, mmap=True)
    adapter = {k.removeprefix('transformer.base_model.model.'): v for k, v in params.items()}
    expected = {'proj_out.weight', 'proj_out.bias'}
    for k in net.state_dict():
        if k.endswith(('.attn.to_q.weight', '.attn.to_k.weight', '.attn.to_v.weight',
                       '.attn.to_out.0.weight', '.ff.net.0.proj.weight', '.ff.net.2.weight',
                       '.proj_mlp.weight')):
            expected.update(k.removesuffix('weight') + f'lora_{ab}.default.weight' for ab in 'AB')
    if adapter.keys() != expected:
        raise ValueError(f'FLUX adapter mismatch: {sorted(adapter.keys() ^ expected)[:4]}')
    for name, module in net.named_children():
        if isinstance(module, nn.ModuleList):
            for i, block in enumerate(module):
                module[i] = StreamBlock(block, f'{name}.{i}.', index, adapter)
        else:
            module.load_state_dict(block_weights(module, name + '.', index, adapter), assign=True)
    return net.eval()


def pack(x):
    b, c, h, w = x.shape
    return x.reshape(b, c, h//2, 2, w//2, 2).permute(0, 2, 4, 1, 3, 5).reshape(b, -1, 4*c)


def unpack(x, h, w):
    return x.reshape(1, h//2, w//2, -1, 2, 2).permute(0, 3, 1, 4, 2, 5).reshape(1, -1, h, w)


class Flux:
    def __init__(self, weights=WEIGHTS, stage=None):
        root = weights / 'flux'
        if not (root / 'prompt.safetensors').exists():
            if stage:
                stage('Preparing the FLUX prompt cache for first use…')
            cache_prompt(root)
            torch.mps.empty_cache()
            if stage:
                stage('Loading FLUX weights…')
        self.prompt = load_file(root / 'prompt.safetensors', device=DEVICE)
        self.vae = autoencoder(root / 'vae/config.json', root / 'vae/diffusion_pytorch_model.safetensors')
        self.net = transformer(weights)

    def __call__(self, image, mask, seed):
        torch.manual_seed(seed)
        posterior = self.vae.encode(image * 2 - 1).latent_dist.sample()
        original = (posterior - self.vae.config.shift_factor) * self.vae.config.scaling_factor
        h, w = original.shape[-2:]
        latents = pack(original).to(DTYPE)
        noise = torch.randn_like(latents)
        noisy = 0.6 * latents + 0.4 * noise
        # Each mask token contains the full 16x16 selection in the same order as OSOR.
        pooled = mask.reshape(1, h, 8, w, 8).permute(0, 2, 4, 1, 3).reshape(1, 64, h, w)
        x = torch.cat([noisy, latents, pack(pooled).to(DTYPE)], dim=-1)
        ids = torch.zeros(h//2, w//2, 3)
        ids[..., 1] = torch.arange(h//2)[:, None]
        ids[..., 2] = torch.arange(w//2)[None, :]
        output = self.net(hidden_states=x, timestep=x.new_tensor([0.4]), guidance=x.new_tensor([30.]),
                          img_ids=ids.reshape(-1, 3).to(DEVICE, DTYPE), txt_ids=x.new_zeros(512, 3),
                          encoder_hidden_states=self.prompt['sequence'],
                          pooled_projections=self.prompt['pooled']).sample
        velocity, logits = output.split([64, 4], dim=-1)
        restored = unpack(noisy - 0.4 * velocity, h, w).float()
        return decode(self.vae, original, restored, unpack(logits, h, w).float())
