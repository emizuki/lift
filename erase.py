"""Erase from an image and mask, or compare paired CORNE-Val fixtures offline."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps
import torch

from engines import DEVICE, load

ROOT = Path(__file__).resolve().parent
SCENES = ('000075', '000001', '000010', '000023', '000197')


def read(path, mode):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert(mode)


def inputs(image, mask, limit):
    if image.size != mask.size:
        raise ValueError('Image and mask must have identical dimensions')
    scale = min(1, limit / max(image.size))
    size = tuple(max(32, round(dim * scale / 16) * 16) for dim in image.size)
    rgb = image.resize(size, Image.Resampling.BICUBIC)
    selection = np.asarray(mask.resize(size, Image.Resampling.NEAREST)) >= 128
    if not selection.any() or selection.all():
        raise ValueError('Use white for the object and black for the background; both must remain after resizing')
    x = torch.from_numpy(np.array(rgb)).permute(2, 0, 1)[None].float() / 255
    m = torch.from_numpy(selection)[None, None].float()
    return x.to(DEVICE), m.to(DEVICE)


def render(result, alpha, original, path):
    rgb = result[0].permute(1, 2, 0).float().cpu().numpy()
    a = alpha[0, 0].float().cpu().numpy()
    if not np.isfinite(rgb).all() or not np.isfinite(a).all():
        raise ArithmeticError('Non-finite pixels from inference')
    raw = Image.fromarray((rgb * 255).round().astype('uint8'))
    matte = Image.fromarray((a * 255).round().astype('uint8'))
    raw.save(path / 'raw.png')
    matte = matte.resize(original.size, Image.Resampling.BILINEAR)
    matte.save(path / 'alpha.png')
    # The native decode can move pixels anywhere. Restore the original outside the predicted edit.
    edit = Image.composite(raw.resize(original.size, Image.Resampling.BICUBIC), original, matte)
    edit.save(path / 'result.png')
    return edit


def errors(edit, source, region, reference):
    predicted = np.array(edit, dtype=np.int16)
    selected = np.asarray(region) >= 128
    target = np.asarray(reference)
    return {'edit_mae': float(np.abs(predicted[selected] - target[selected]).mean()),
            'outside_change': float(np.abs(predicted[~selected] - np.asarray(source)[~selected]).mean())}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=('lama', 'sdxl', 'flux'))
    parser.add_argument('--image', type=Path)
    parser.add_argument('--mask', type=Path, help='White is the object to remove')
    parser.add_argument('--samples', nargs='+', help='CORNE-Val IDs; repeat each shape to time warm inference')
    parser.add_argument('--output', type=Path, default=ROOT / 'results')
    parser.add_argument('--size', type=int, choices=(256, 384, 512, 640, 768, 1024), default=512)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if bool(args.image) != bool(args.mask) or (args.samples and args.image):
        parser.error('Supply both --image and --mask, or use --samples')
    if args.samples and not all(len(s) == 6 and s.isascii() and s.isdigit() for s in args.samples):
        parser.error('Use six-digit CORNE-Val IDs')
    out = args.output / args.model
    samples = [args.image.stem] if args.image else args.samples or SCENES
    paths = ROOT / 'samples'
    engine = None
    timings = []
    for key in samples:
        source = read(args.image or paths / 'shot' / f'{key}.png', 'RGB')
        mask = read(args.mask or paths / 'mask_sam' / f'{key}.png', 'L')
        x, m = inputs(source, mask, args.size)
        torch.mps.synchronize()
        if engine is None:
            start = perf_counter()
            engine = load(args.model)
            torch.mps.synchronize()
            load_s = perf_counter() - start
            print(f'{args.model} loaded in {load_s:.2f}s', flush=True)
        record = {'scene': key, 'size': list(x.shape[-2:][::-1])}
        for label in (['first_s'] if args.image else ['first_s', 'warm_s']):
            start = perf_counter()
            rgb, alpha = engine(x, m, args.seed)
            torch.mps.synchronize()
            record[label] = perf_counter() - start
        path = out / key
        path.mkdir(parents=True, exist_ok=True)
        result = render(rgb, alpha, source, path)
        if not args.image:
            record.update(errors(result, source, read(paths / 'mask_eff' / f'{key}.png', 'L'),
                                 read(paths / 'bg' / f'{key}.png', 'RGB')))
        timings.append(record)
        print(json.dumps(record), path / 'result.png', flush=True)
    report = {'model': args.model, 'seed': args.seed, 'load_s': load_s, 'scenes': timings}
    (out / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
