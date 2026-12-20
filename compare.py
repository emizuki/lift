"""Run models one process at a time and compare the same crops on CORNE-Val."""
import argparse
import json
from pathlib import Path
import re
from statistics import mean, median
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parent
MODELS = {'lama': 'Big-LaMa', 'sdxl': 'OSOR-SDXL', 'flux': 'OSOR-FLUX'}


def benchmark(model, args):
    command = ['/usr/bin/time', '-l', sys.executable, ROOT / 'erase.py', model,
               '--size', str(args.size), '--output', args.output]
    if args.samples:
        command.extend(['--samples', *args.samples])
    run = subprocess.run(command, stderr=subprocess.PIPE, text=True)
    if run.returncode:
        sys.exit(run.stderr)
    stats = json.loads((args.output / model / 'metrics.json').read_text())
    scenes = stats['scenes']
    peak = int(re.search(r'(\d+)\s+peak memory footprint', run.stderr)[1]) / 2**30
    summary = {'model': model, 'load_s': stats['load_s'], 'first_s': scenes[0]['first_s'],
               'warm_median_s': median(s['warm_s'] for s in scenes), 'peak_GiB': peak,
               'edit_mae': mean(s['edit_mae'] for s in scenes),
               'outside_change': mean(s['outside_change'] for s in scenes)}
    print(json.dumps(summary), flush=True)
    return summary, [s['scene'] for s in scenes]


def crop_box(mask):
    x0, y0, x1, y1 = mask.getbbox()
    side = min(mask.width, mask.height, round(max(x1 - x0, y1 - y0) * 1.5))
    x = min(mask.width - side, max(0, (x0 + x1 - side) // 2))
    y = min(mask.height - side, max(0, (y0 + y1 - side) // 2))
    return x, y, x + side, y + side


def comparison(output, models, scenes):
    labels = ['Source', *[MODELS[m] for m in models], 'Reference']
    side, gap, heading = 300, 6, 44
    sheet = Image.new('RGB', ((side + gap) * len(labels) - gap, heading + (side + gap) * len(scenes) - gap), '#191919')
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype('Helvetica.ttc', 20)
    for col, name in enumerate(labels):
        draw.text((col * (side + gap) + side // 2, heading // 2), name, font=font, anchor='mm', fill='white')
    for row, scene in enumerate(scenes):
        samples = ROOT / 'samples'
        with Image.open(samples / 'mask_eff' / f'{scene}.png') as mask:
            box = crop_box(mask)
        paths = [samples / 'shot' / f'{scene}.png', *[output / m / scene / 'result.png' for m in models],
                 samples / 'bg' / f'{scene}.png']
        for col, src in enumerate(paths):
            with Image.open(src) as im:
                patch = im.crop(box).resize((side, side), Image.Resampling.LANCZOS)
                sheet.paste(patch, (col * (side + gap), heading + row * (side + gap)))
    sheet.save(output / 'comparison.png')
    ImageOps.contain(sheet, (980, 1100), Image.Resampling.LANCZOS).save(output / 'preview.png')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS))
    parser.add_argument('--samples', nargs='+', help='CORNE-Val IDs')
    parser.add_argument('--size', type=int, default=512, help='Maximum long edge for inference')
    parser.add_argument('--output', type=Path, default=ROOT / 'results')
    args = parser.parse_args()
    summaries = []
    for model in args.models:
        summary, scenes = benchmark(model, args)
        summaries.append(summary)
        (args.output / 'summary.json').write_text(json.dumps(summaries, indent=2) + '\n')
        comparison(args.output, [s['model'] for s in summaries], scenes)


if __name__ == '__main__':
    main()
