"""Local MPS inference. Inputs: RGB and white-to-remove mask, NCHW floats in [0,1]."""
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

WEIGHTS = Path(__file__).resolve().parent / 'weights'
DEVICE = 'mps'


def fuse(weight, down, up):
    # Both OSOR adapters have lora_alpha == rank. B is a matrix or a 1x1 conv.
    delta = up.float().flatten(1) @ down.float().flatten(1)
    return weight.float() + delta.reshape(weight.shape)


def autoencoder(config, weights):
    from diffusers import AutoencoderKL
    with torch.device('meta'):
        vae = AutoencoderKL.from_config(json.loads(config.read_text()))
    vae.load_state_dict(load_file(weights), assign=True)
    return vae.eval().to(DEVICE, dtype=torch.float32)


class LaMa:
    def __init__(self, weights=WEIGHTS):
        self.model = torch.jit.load(str(weights / 'big-lama.pt'), map_location='cpu').eval().to(DEVICE)

    def __call__(self, image, mask, seed):
        return self.model(image, mask).clamp(0, 1), mask


class SDXL:
    def __init__(self, weights=WEIGHTS):
        from diffusers import DDPMScheduler, UNet2DConditionModel
        config = json.loads((weights / 'unet.json').read_text())
        with torch.device('meta'):
            self.net = UNet2DConditionModel.from_config(config, out_channels=5)
        base = load_file(weights / 'unet.safetensors')
        adapter = load_file(weights / 'phase2.safetensors')
        if len(adapter) != 2 * 771 + 2:
            raise ValueError('Expected 771 SDXL Phase II LoRA pairs and the trained output head')
        for key, weight in base.items():
            prefix = 'unet.' + key.removesuffix('.weight')
            a = prefix + '.lora_A.default.weight'
            if key.startswith('conv_out.'):
                weight = adapter.pop('unet.' + key)
            elif a in adapter:
                down = adapter.pop(a).to(DEVICE)
                up = adapter.pop(prefix + '.lora_B.default.weight').to(DEVICE)
                weight = fuse(weight.to(DEVICE), down, up)
            # Keep only the fused UNet in FP16. The SDXL VAE needs FP32 dynamic range.
            base[key] = weight.to(DEVICE, torch.float16)
        if adapter:
            raise ValueError(f'Unused adapter keys: {list(adapter)[:4]}')
        self.net.load_state_dict(base, assign=True)
        self.net.eval()
        self.vae = autoencoder(weights / 'vae.json', weights / 'vae.safetensors')
        self.prompt = {k: v.to(DEVICE, torch.float16)
                       for k, v in load_file(weights / 'prompt.safetensors').items()}
        scheduler = DDPMScheduler.from_config(json.loads((weights / 'scheduler.json').read_text()))
        self.t = torch.tensor([400], device=DEVICE)
        alpha = scheduler.alphas_cumprod[400]
        self.signal, self.noise = float(alpha.sqrt()), float((1 - alpha).sqrt())

    def __call__(self, image, mask, seed):
        h, w = image.shape[-2:]
        torch.manual_seed(seed)
        original = self.vae.encode(image * 2 - 1).latent_dist.sample() * self.vae.config.scaling_factor
        noisy = original * self.signal + torch.randn_like(original) * self.noise
        x = torch.cat([noisy, F.max_pool2d(mask, 8), original], dim=1).half()
        cond = {'text_embeds': self.prompt['pooled_prompt_embeds'],
                'time_ids': x.new_tensor([[h, w, 0, 0, h, w]])}
        prediction = self.net(x, self.t, self.prompt['prompt_embeds'], added_cond_kwargs=cond).sample
        eps, logits = prediction.float().split([4, 1], dim=1)
        # DDPM predicted original at t=400, epsilon prediction, clip_sample=false.
        restored = (noisy - eps * self.noise) / self.signal
        return decode(self.vae, original, restored, logits)


def decode(vae, original, restored, logits):
    alpha = logits.sigmoid()
    latents = torch.lerp(original, restored, alpha)
    rgb = vae.decode(latents / vae.config.scaling_factor + (vae.config.shift_factor or 0)).sample
    return (rgb * 0.5 + 0.5).clamp(0, 1), F.interpolate(alpha, scale_factor=8, mode='bilinear')


def load(name, weights=WEIGHTS, stage=None):
    if not torch.backends.mps.is_available():
        raise RuntimeError('Requires PyTorch with Metal support on a Mac')
    torch.mps.set_per_process_memory_fraction(0.80)
    if name == 'flux':
        from flux import Flux
        return Flux(weights, stage)
    return {'sdxl': SDXL, 'lama': LaMa}[name](weights)
