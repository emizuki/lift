"""Fetch the benchmark inputs. Add --flux only after obtaining FLUX.1-Fill-dev access."""
import argparse
import hashlib
import subprocess

from erase import ROOT, SCENES
from engines import WEIGHTS
from library import FILL_FILES, FILL_REPO, FILL_REVISION, MODELS

CORNE = 'https://huggingface.co/datasets/QinmingZhou/CORNE-Val/resolve/6d1c6c9bd0822e16bb5293b3d9ef2f6269222baf'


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
    for model in ('lama', 'sdxl'):
        for name, asset in MODELS[model].items():
            fetch(asset.url, WEIGHTS / name, asset.sha)
    if args.flux:
        from huggingface_hub import snapshot_download
        snapshot_download(FILL_REPO, revision=FILL_REVISION, local_dir=WEIGHTS / 'flux',
                          max_workers=3, allow_patterns=list(FILL_FILES))
        adapter = MODELS['flux']['flux_phase2.pth']
        fetch(adapter.url, WEIGHTS / 'flux_phase2.pth', adapter.sha)
    print('Assets ready:', ROOT)


if __name__ == '__main__':
    main()
