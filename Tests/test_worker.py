import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

import worker


class CropTests(unittest.TestCase):
    def test_small_selection_stays_at_native_scale_with_context_at_image_edge(self):
        image = Image.new('RGB', (1501, 903))
        image.putpixel((1488, 19), (73, 98, 11))
        mask = Image.new('L', image.size)
        mask.paste(255, (1480, 0, 1501, 24))
        crop = worker.prepare(image, mask, 'flux', 512)
        x, y, right, bottom = crop.box
        self.assertEqual((right, y), (1501, 0))
        self.assertGreater(x, 0)
        self.assertGreater(1480 - x, 64)
        self.assertGreater(bottom - 24, 64)
        self.assertEqual(crop.image.getpixel((1488 - x, 19)), (73, 98, 11))
        self.assertEqual(crop.mask.getpixel((1500 - x, 0)), 255)

    def test_downscaling_keeps_a_one_pixel_stroke_and_pads_without_stretching(self):
        image = Image.new('RGB', (2051, 61))
        mask = Image.new('L', image.size)
        mask.paste(255, (0, 3, 2051, 4))
        crop = worker.prepare(image, mask, 'sdxl', 512)
        self.assertEqual(crop.content, (512, 15))
        self.assertEqual(crop.image.size, (512, 32))
        self.assertEqual(crop.mask.size, crop.image.size)
        self.assertEqual(crop.mask.getextrema(), (0, 255))

    def test_tiny_lama_selection_leaves_context_and_returns_original_dimensions(self):
        for size in [(1, 3), (3, 1), (7, 5)]:
            with self.subTest(size=size):
                image = Image.new('RGB', size, 'black')
                mask = Image.new('L', size)
                mask.putpixel((0, 0), 255)
                crop = worker.prepare(image, mask, 'lama', 512)
                self.assertEqual(crop.image.size, (32, 32))
                self.assertEqual(crop.mask.getextrema(), (0, 255))
                crop.apply(image, Image.new('RGB', crop.image.size, 'red'), crop.mask)
                self.assertEqual(image.size, size)
                self.assertEqual(image.getpixel((0, 0)), (255, 0, 0))
                self.assertEqual(image.getpixel((size[0]-1, size[1]-1)), (0, 0, 0))

    def test_lama_extends_over_object_fringe_but_not_the_background(self):
        image = Image.new('RGB', (113, 97))
        mask = Image.new('L', image.size)
        mask.paste(255, (30, 30, 60, 60))
        crop = worker.prepare(image, mask, 'lama', 512)
        crop.apply(image, Image.new('RGB', crop.image.size, 'white'), crop.mask)
        self.assertEqual(image.getpixel((30, 30)), (255, 255, 255))
        self.assertGreater(image.getpixel((29, 42))[0], 0)
        self.assertEqual(image.getpixel((20, 42)), (0, 0, 0))

    def test_predicted_shadow_survives_while_distant_edits_and_alpha_changes_do_not(self):
        for model in ['flux', 'sdxl']:
            with self.subTest(model=model):
                image = Image.new('RGBA', (1003, 701), (7, 20, 31, 103))
                image.putpixel((513, 411), (33, 66, 99, 211))
                opacity = image.getchannel('A').tobytes()
                mask = Image.new('L', image.size)
                mask.paste(255, (480, 360, 550, 430))
                crop = worker.prepare(image, mask, model, 512)
                matte = Image.new('L', crop.image.size, 255)
                matte.putpixel((514 - crop.box[0], 443 - crop.box[1]), 0)
                crop.apply(image, Image.new('RGB', crop.image.size, 'white'), matte)
                self.assertEqual(image.getchannel('A').tobytes(), opacity)
                self.assertEqual(image.getpixel((513, 411)), (255, 255, 255, 211))
                self.assertEqual(image.getpixel((515, 443)), (255, 255, 255, 103))
                for point in [(514, 443), (515, 530), (10, 10)]:
                    self.assertEqual(image.getpixel(point), (7, 20, 31, 103))

    def test_rescaled_edit_keeps_far_side_of_panorama_bit_exact(self):
        image = Image.new('RGBA', (3073, 301), (17, 29, 51, 72))
        mask = Image.new('L', image.size)
        mask.paste(255, (1250, 90, 1900, 225))
        crop = worker.prepare(image, mask, 'sdxl', 512)
        crop.apply(image, Image.new('RGB', crop.image.size, 'red'), Image.new('L', crop.image.size, 255))
        self.assertEqual(image.size, (3073, 301))
        self.assertEqual(image.getpixel((1250, 90)), (255, 0, 0, 72))
        self.assertEqual(image.getpixel((1899, 224)), (255, 0, 0, 72))
        self.assertEqual(image.getpixel((3060, 220)), (17, 29, 51, 72))

    def test_transparent_pixels_do_not_select_hidden_white_mask_values(self):
        image = Image.new('RGB', (27, 49))
        mask = Image.new('RGBA', image.size, (255, 255, 255, 0))
        mask.paste((255, 255, 255, 255), (7, 5, 21, 22))
        crop = worker.prepare(image, mask, 'flux', 512)
        self.assertEqual(crop.mask.getbbox(), (7, 5, 21, 22))

    def test_rejects_empty_full_and_mismatched_masks(self):
        image = Image.new('RGB', (199, 157))
        for mask in [Image.new('L', image.size), Image.new('L', image.size, 255), Image.new('L', (10, 20))]:
            with self.assertRaises(ValueError):
                worker.prepare(image, mask, 'lama', 512)


class ProtocolTests(unittest.TestCase):
    def test_only_complete_png_replaces_previous_output(self):
        with TemporaryDirectory() as folder:
            output = Path(folder) / 'edit.png'
            worker._save(Image.new('RGBA', (21, 13), (50, 30, 10, 241)), output)
            with self.assertRaises(OSError):
                worker._save(Image.new('F', (17, 31)), output)
            with Image.open(output) as result:
                self.assertEqual(result.format, 'PNG')
                self.assertEqual(result.size, (21, 13))
                self.assertEqual(result.getpixel((13, 8)), (50, 30, 10, 241))
            self.assertEqual(list(Path(folder).iterdir()), [output])

    def test_output_cannot_alias_input_through_a_linked_directory(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            alias = path / 'alias'
            alias.symlink_to(path)
            image = path / 'input.png'
            mask = path / 'mask.png'
            Image.new('RGB', (37, 53)).save(image)
            Image.new('L', (37, 53)).save(mask)
            for source in (image, mask):
                request = dict(action='erase', model='lama', size=512, root=folder,
                               image=str(image), mask=str(mask), output=str(alias / source.name))
                with self.assertRaisesRegex(ValueError, 'output'):
                    worker.Worker(self.fail).erase(request)

    def test_missing_model_rejects_valid_request_before_inference(self):
        with TemporaryDirectory() as folder:
            image = Path(folder) / 'image.png'
            mask = Path(folder) / 'mask.png'
            output = Path(folder) / 'result.png'
            Image.new('RGB', (61, 37)).save(image)
            selection = Image.new('L', (61, 37))
            selection.paste(255, (32, 19, 44, 30))
            selection.save(mask)
            request = dict(action='erase', model='flux', root=folder, size=512,
                           image=str(image), mask=str(mask), output=str(output))
            process = subprocess.run([sys.executable, '-E', '-s', '-B', '-u', worker.__file__],
                                     input=json.dumps(request) + '\n', text=True, capture_output=True, check=True)
            events = [json.loads(line) for line in process.stdout.splitlines()]
            self.assertEqual([e['event'] for e in events], ['stage', 'error'])
            self.assertIn('install', events[-1]['message'].lower())
            self.assertFalse(output.exists())

    def test_invalid_requests_get_one_error_each_without_overwriting_output(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            image, mask, result = (path / name for name in ('input.png', 'mask.png', 'output.png'))
            Image.new('RGBA', (37, 53)).save(image)
            Image.new('L', (37, 53), 255).save(mask)
            result.write_bytes(b'previous result')
            request = dict(action='erase', model='lama', size=512, root=folder,
                           image=str(image), mask=str(mask), output=str(result))
            lines = ['{bad json', '[]', json.dumps(request), json.dumps(dict(request, model='../lama')),
                     json.dumps(dict(request, size=0)), json.dumps(dict(request, root='relative'))]
            process = subprocess.run([sys.executable, '-E', '-s', '-B', '-u', worker.__file__],
                                     input='\n'.join(lines) + '\n', text=True, capture_output=True, check=True)
            events = [json.loads(line) for line in process.stdout.splitlines()]
            self.assertEqual([e['event'] for e in events], ['error'] * len(lines))
            self.assertIn('mask', events[2]['message'].lower())
            self.assertEqual(result.read_bytes(), b'previous result')


if __name__ == '__main__':
    unittest.main()
