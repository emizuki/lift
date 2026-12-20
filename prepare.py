"""Fetch the benchmark inputs. Add --flux only after obtaining FLUX.1-Fill-dev access."""
import argparse
import hashlib
import subprocess

from erase import ROOT, SCENES
from engines import WEIGHTS

SDXL = 'https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1/resolve/115134f363124c53c7d878647567d04daf26e41e'
OSOR = 'https://huggingface.co/eerie-road/osor-sdxl/resolve/a14effb4aabab39cbcbefd7517d2af147ff4d283'
CORNE = 'https://huggingface.co/datasets/QinmingZhou/CORNE-Val/resolve/6d1c6c9bd0822e16bb5293b3d9ef2f6269222baf'
FLUX = 'https://huggingface.co/QinmingZhou/OSOR/resolve/9288156766b1df44e5f50fb697876a6f2fd8c062'


def fetch(url, path, sha=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    local = path if path.is_file() else path.with_suffix(path.suffix + '.part')
    if local != path:
        subprocess.run(['curl', '-fL', '-C', '-', '-o', local, url], check=True)
    if sha:
        with local.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != sha:
                raise ValueError(f'Checksum mismatch: {local}')
    if local != path:
        local.rename(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--flux', action='store_true', help='Also download the gated FLUX base and its OSOR adapter')
    args = parser.parse_args()
    for scene in SCENES:
        for folder in ('shot', 'mask_sam', 'bg', 'mask_eff'):
            file = f'{folder}/{scene}.png'
            fetch(f'{CORNE}/{file}', ROOT / 'samples' / file)
    fetch('https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt',
          WEIGHTS / 'big-lama.pt', '344c77bbcb158f17dd143070d1e789f38a66c04202311ae3a258ef66667a9ea9')
    for model, sha in [('unet', '6470840731e98cc16713ddf3ac7ee458c9fdbcb881a98c6727cd4a938f227d3f'),
                       ('vae', '4ad62825e5c8b31eefb77355ba6693785619bf7d669d9b1a6fd9f19dec6d65b3')]:
        fetch(f'{SDXL}/{model}/config.json', WEIGHTS / f'{model}.json')
        fetch(f'{SDXL}/{model}/diffusion_pytorch_model.fp16.safetensors', WEIGHTS / f'{model}.safetensors', sha)
    fetch(f'{SDXL}/scheduler/scheduler_config.json', WEIGHTS / 'scheduler.json')
    fetch(f'{OSOR}/fixed_prompt_embeds.safetensors', WEIGHTS / 'prompt.safetensors',
          '93bc3ef2fe9e1616c164450aa58f9f34ba23569215722158d83a3fb5ad157e50')
    fetch(f'{OSOR}/sdxlinpainting_phase2.safetensors', WEIGHTS / 'phase2.safetensors',
          'fff6bea76360666f1233dbf74840f45a438140f2c0f093365ef017ebd7a457ff')
    if args.flux:
        from huggingface_hub import snapshot_download
        snapshot_download('black-forest-labs/FLUX.1-Fill-dev', revision='7326a96224b2513681b5d97281c83af967926bb6',
                          local_dir=WEIGHTS / 'flux', max_workers=3,
                          allow_patterns=['transformer/*', 'vae/*', 'text_encoder*/*', 'tokenizer*/*'])
        fetch(f'{FLUX}/osor-fluxfill/weights/fluxfill_phase2.pth', WEIGHTS / 'flux_phase2.pth',
              'de3d70b35b48ca1529954474e315a3c3b3b6fb22318bfbc1853b3a61d223b307')
    print('Assets ready:', ROOT)


if __name__ == '__main__':
    main()
