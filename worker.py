"""Persistent JSON-lines eraser for Lift. One installed model per process."""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image, ImageChops, ImageFilter

NAMES = {'lama': 'Big-LaMa', 'sdxl': 'SDXL', 'flux': 'FLUX'}


def _pad(image, size):
    if size == image.size:
        return image
    edges = [(0, size[1] - image.height), (0, size[0] - image.width)]
    if image.mode == 'RGB':
        edges.append((0, 0))
    return Image.fromarray(np.pad(np.asarray(image), edges, mode='edge'))


def _vicinity(mask):
    # Keep predicted shadows, not unrelated changes elsewhere in the crop.
    left, top, right, bottom = mask.getbbox()
    radius = min(96, max(8, round(max(right - left, bottom - top) * 0.35)))
    # Two binary 1-D passes implement a wide dilation in linear time. Each
    # kernel is shorter than 255, so even one white pixel survives averaging.
    for extent in [(radius, 0), (0, radius)]:
        mask = mask.filter(ImageFilter.BoxBlur(extent)).point(lambda v: 255 if v else 0)
    return mask.filter(ImageFilter.GaussianBlur(radius / 6))


@dataclass
class Crop:
    box: tuple[int, int, int, int]
    content: tuple[int, int]
    image: Image.Image
    mask: Image.Image
    guard: Image.Image

    def apply(self, source, result, matte):
        if result.size != self.image.size or matte.size != self.image.size:
            raise ValueError('The model returned an unexpected image size.')
        if self.content != result.size:
            bounds = (0, 0, *self.content)
            result = result.crop(bounds)
            matte = matte.crop(bounds)
        matte = ImageChops.multiply(matte, self.guard)
        left, top, right, bottom = self.box
        size = right - left, bottom - top
        if size != self.content:
            result = result.resize(size, Image.Resampling.BICUBIC)
            matte = matte.resize(size, Image.Resampling.BILINEAR)
        if source.mode == 'RGBA':
            region = source if size == source.size else source.crop(self.box)
            result.putalpha(region.getchannel('A'))
        source.paste(result, self.box, matte)


def prepare(image, mask, model, limit):
    if image.size != mask.size:
        raise ValueError('The image and mask must have the same dimensions.')
    if 'A' in mask.getbands():
        mask = ImageChops.multiply(mask.convert('L'), mask.getchannel('A'))
    elif mask.mode != 'L':
        mask = mask.convert('L')
    mask = mask.point(lambda v: 255 if v >= 128 else 0)
    bounds = mask.getbbox()
    if not bounds:
        raise ValueError('The mask is empty. Brush over the object to remove.')
    if mask.getextrema()[0] == 255:
        raise ValueError('Leave some background outside the mask.')
    left, top, right, bottom = bounds
    margin = max(64, max(right - left, bottom - top) // 2)

    def interval(start, end, length):
        span = min(length, max(min(512, limit), end - start + 2 * margin))
        origin = max(0, min(length - span, (start + end - span) // 2))
        return origin, origin + span

    x, x2 = interval(left, right, image.width)
    y, y2 = interval(top, bottom, image.height)
    box = (x, y, x2, y2)
    rgb = image
    if box != (0, 0, *image.size):
        rgb = image.crop(box)
        mask = mask.crop(box)
    if rgb.mode != 'RGB':
        rgb = rgb.convert('RGB')
    scale = (limit // 16 * 16) / max(rgb.size)
    if scale < 1:
        size = tuple(max(1, round(dim * scale)) for dim in rgb.size)
        rgb = rgb.resize(size, Image.Resampling.BICUBIC)
        # Preserve thin brush strokes that nearest-neighbor sampling can miss.
        coverage = mask.convert('F').resize(size, Image.Resampling.BOX)
        mask = Image.fromarray((np.asarray(coverage) > 0).astype('uint8') * 255)
        if mask.getextrema()[0] == 255:
            raise ValueError('Leave more background outside the mask or choose a larger processing size.')
    if model == 'lama':
        expanded = mask.filter(ImageFilter.MaxFilter(5))
        if not expanded.getextrema()[0]:
            guard = ImageChops.lighter(mask, expanded.filter(ImageFilter.GaussianBlur(1)))
            mask = expanded
        else:
            guard = mask
    else:
        guard = _vicinity(mask)
    # Align to the FLUX token grid without stretching odd or very narrow crops.
    padded = tuple(max(32, (dim + 15) // 16 * 16) for dim in rgb.size)
    return Crop(box, rgb.size, _pad(rgb, padded), _pad(mask, padded), guard)


def _pixels(tensor):
    values = tensor.float().cpu().numpy()
    if not np.isfinite(values).all():
        raise ArithmeticError('The model returned invalid pixels. Try a smaller processing size.')
    return Image.fromarray((values * 255).round().astype('uint8'))


def _save(image, output):
    with NamedTemporaryFile(dir=output.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            image.save(stream, format='PNG')
            stream.flush()
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)


class Worker:
    def __init__(self, stage):
        self.stage = stage
        self.weights = None
        self.engine = None

    def erase(self, request):
        if not isinstance(request, dict) or request.get('action') != 'erase':
            raise ValueError('Expected an erase request.')
        model = request.get('model')
        if not isinstance(model, str) or model not in NAMES:
            raise ValueError('Unknown eraser model.')
        size = request.get('size')
        if type(size) is not int or not 32 <= size <= 1024:
            raise ValueError('Processing size must be between 32 and 1024 pixels.')
        root, image, mask, output = (Path(request[key]) for key in ('root', 'image', 'mask', 'output'))
        if not all(p.is_absolute() for p in (root, image, mask, output)):
            raise ValueError('Use absolute paths for the model store and images.')
        if output in (image, mask) or (output.exists() and (output.samefile(image) or output.samefile(mask))):
            raise ValueError('The output must not replace the input image or mask.')
        weights = root / model
        if self.weights is not None and self.weights != weights:
            raise ValueError('Restart the eraser before changing models.')
        with Image.open(image, formats=['PNG']) as source, Image.open(mask, formats=['PNG']) as selection:
            if source.mode not in ('RGB', 'RGBA'):
                raise ValueError('Use an RGB or RGBA image.')
            crop = prepare(source, selection, model, size)
            if self.engine is None:
                self.stage(f'Loading {NAMES[model]}…')
                from library import MODELS, installed
                if not installed(root, model):
                    raise ValueError(f'Install {NAMES[model]} in the model library before erasing.')
                if model == 'lama':
                    with (weights / 'big-lama.pt').open('rb') as file:
                        digest = hashlib.file_digest(file, 'sha256').hexdigest()
                    if digest != MODELS['lama']['big-lama.pt'].sha:
                        raise ValueError('Big-LaMa failed verification. Reinstall it in the model library.')
            import torch
            from erase import inputs
            from engines import load
            with torch.inference_mode():
                if self.engine is None:
                    self.engine = load(model, weights, self.stage)
                    self.weights = weights
                self.stage(f'Erasing with {NAMES[model]}…')
                x, m = inputs(crop.image, crop.mask, size)
                rgb, alpha = self.engine(x, m, 42)
                result = _pixels(rgb[0].permute(1, 2, 0))
                matte = _pixels(alpha[0, 0])
            self.stage('Applying changes…')
            crop.apply(source, result, matte)
            _save(source, output)


def serve(pipe):
    def emit(event, **fields):
        print(json.dumps(dict(event=event, **fields)), file=pipe, flush=True)

    worker = Worker(lambda message: emit('stage', message=message))
    for line in sys.stdin.buffer:
        try:
            worker.erase(json.loads(line))
        except Exception as exc:
            # A bad request or model failure must not terminate the session.
            emit('error', message=str(exc).strip() or type(exc).__name__)
        else:
            emit('done')


if __name__ == '__main__':
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', DIFFUSERS_OFFLINE='1')
    # Reserve the original stdout pipe for the protocol, even for native libraries.
    with os.fdopen(os.dup(sys.stdout.fileno()), 'w', encoding='utf-8') as pipe:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        serve(pipe)
