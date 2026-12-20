import fcntl
import hashlib
import io
import json
import os
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

import library


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.server.seen.append((self.headers.get('Range'), self.headers.get('Authorization')))
        status, headers, data = self.server.responses.pop(0)
        self.send_response(status)
        for key, value in headers.items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


class ModelLibraryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.project = Path(temp.name) / 'Project'
        self.weights = self.project / 'weights'
        self.weights.mkdir(parents=True)
        self.root = Path(temp.name) / 'Store'
        self.source = self.weights / 'big-lama.pt'
        self.source.write_bytes(b'model')
        self.target = self.root / 'lama' / 'big-lama.pt'
        self.models = {
            'lama': {'big-lama.pt': self.asset(b'model')},
            'sdxl': {'unet.json': self.asset(b'{}')},
            'flux': {'flux/vae/config.json': self.asset(b'{}'), 'flux_phase2.pth': self.asset(b'abc')},
        }
        self.enterContext(patch.object(library, 'MODELS', self.models))

    def asset(self, data, url=''):
        return library.Asset(len(data), hashlib.sha256(data).hexdigest(), url)

    def server(self, *responses):
        server = HTTPServer(('127.0.0.1', 0), Handler)
        self.addCleanup(server.server_close)
        server.url = f'http://127.0.0.1:{server.server_port}'
        server.responses = list(responses)
        server.seen = []
        thread = threading.Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        return server

    def request(self, action, model='lama', error=False, **options):
        payload = dict(root=str(self.root), action=action, model=model) | options
        output = io.StringIO()
        with patch('sys.stdin', io.StringIO(json.dumps(payload) + '\n')), redirect_stdout(output):
            library.main()
        self.events = [json.loads(line) for line in output.getvalue().splitlines()]
        final = self.events[-1]
        self.assertEqual(final['event'], 'error' if error else 'done', final)
        if error:
            return final['message']
        return {m['id']: m for m in final['models']}

    def test_import_is_independent_and_changed_files_invalidate_install(self):
        models = self.request('import', source=str(self.project))
        self.assertEqual(set(models), {'lama', 'flux', 'sdxl'})
        self.assertEqual(models['lama'], dict(id='lama', bytes=5, partial=0, installed=True, damaged=False))
        self.assertEqual(self.events[-2], dict(event='progress', completed=5, total=5, file='big-lama.pt'))
        self.source.write_bytes(b'other')
        self.assertEqual(self.target.read_bytes(), b'model')
        self.target.write_bytes(b'wrong')
        damaged = self.request('list')['lama']
        self.assertFalse(damaged['installed'])
        self.assertTrue(damaged['damaged'])
        self.assertFalse(self.request('delete')['lama']['damaged'])
        self.assertEqual(self.source.read_bytes(), b'other')

    def test_browsing_the_library_in_finder_does_not_prevent_reinstall(self):
        self.request('import', source=str(self.weights))
        (self.target.parent / '.DS_Store').write_bytes(b'finder metadata')
        self.request('delete')
        self.assertTrue(self.request('import', source=str(self.weights))['lama']['installed'])

    def test_same_size_wrong_lama_is_not_published(self):
        self.source.write_bytes(b'wrong')
        self.assertIn('big-lama.pt', self.request('import', source=str(self.weights), error=True))
        self.assertFalse(self.target.exists())
        self.assertFalse(self.request('list')['lama']['installed'])

    def test_flux_is_atomic_and_generated_embeddings_are_excluded(self):
        vae = self.weights / 'flux/vae'
        vae.mkdir(parents=True)
        (vae / 'config.json').write_bytes(b'{}')
        (self.weights / 'flux/prompt.safetensors').write_bytes(b'local cache')
        self.request('import', 'flux', source=str(self.weights), error=True)
        self.assertFalse((self.root / 'flux').exists())
        (self.weights / 'flux_phase2.pth').write_bytes(b'abc')
        models = self.request('import', 'flux', source=str(self.weights))
        self.assertTrue(models['flux']['installed'])
        self.assertEqual((self.root / 'flux/flux/vae/config.json').read_bytes(), b'{}')
        self.assertFalse((self.root / 'flux/flux/prompt.safetensors').exists())
        self.request('import', source=str(self.weights))
        self.assertTrue(self.request('delete')['flux']['installed'])

    def test_delete_rejects_foreign_directories_traversal_and_links(self):
        self.root.mkdir()
        (self.root / 'lama').symlink_to(self.weights)
        self.assertFalse(self.request('list')['lama']['damaged'])
        self.request('delete', error=True)
        self.request('import', source=str(self.weights), error=True)
        self.request('delete', '../Project/weights', error=True)
        self.request('delete', 'flux', root=str(self.project / '..' / 'Store'), error=True)
        (self.weights / 'flux').mkdir()
        original = self.weights / 'flux/precious'
        original.write_text('keep')
        self.request('delete', 'flux', root=str(self.weights), error=True)
        self.assertEqual(original.read_text(), 'keep')
        self.assertEqual(self.source.read_bytes(), b'model')

    def test_symlinked_ancestor_cannot_redirect_deletion(self):
        self.request('import', source=str(self.project))
        alias = self.project / 'alias'
        alias.symlink_to(self.root.parent)
        self.request('delete', root=str(alias / self.root.name), error=True)
        self.assertEqual(self.target.read_bytes(), b'model')

    def test_cancelled_import_is_not_a_download(self):
        vae = self.weights / 'flux/vae'
        vae.mkdir(parents=True)
        (vae / 'config.json').write_bytes(b'{}')
        self.request('import', 'flux', source=str(self.weights), error=True)
        self.assertEqual(self.request('list')['flux']['partial'], 0)
        self.assertFalse((self.root / 'flux').exists())

    def test_list_reaps_abandoned_import_but_not_a_live_transfer(self):
        self.request('import', source=str(self.weights))
        stage = self.root / '.lama.import'
        self.target.parent.rename(stage)
        fd = os.open(self.root, os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            self.assertFalse(self.request('list')['lama']['installed'])
            self.assertTrue(stage.exists())
        finally:
            os.close(fd)
        self.assertFalse(self.request('list')['lama']['installed'])
        self.assertFalse(stage.exists())
        self.assertEqual(self.source.read_bytes(), b'model')

    def test_list_does_not_reap_foreign_content_in_abandoned_import(self):
        self.request('import', source=str(self.weights))
        stage = self.root / '.lama.import'
        self.target.parent.rename(stage)
        original = stage / 'original.png'
        original.write_bytes(b'keep')
        self.assertTrue(self.request('list')['lama']['damaged'])
        self.assertEqual(original.read_bytes(), b'keep')
        self.request('import', source=str(self.project), error=True)
        self.assertFalse(self.request('delete')['lama']['damaged'])
        self.assertFalse((stage / self.target.name).exists())
        self.assertEqual(original.read_bytes(), b'keep')

    def test_list_reclaims_empty_cancelled_downloads(self):
        hub = self.server((200, {}, b''))
        self.models['lama']['big-lama.pt'] = self.asset(b'model', hub.url)
        self.request('download', error=True)
        self.assertEqual(self.request('list')['lama']['partial'], 0)
        self.assertFalse((self.root / '.lama.partial').exists())
        # A process can also die between mkdir and the ownership marker.
        (self.root / '.lama.partial').mkdir()
        self.assertEqual(self.request('list')['lama']['partial'], 0)
        self.assertFalse((self.root / '.lama.partial').exists())

    def test_foreign_staging_paths_do_not_block_other_models_or_get_adopted(self):
        self.root.mkdir()
        partial = self.root / '.flux.partial'
        partial.mkdir()
        original = partial / 'notes'
        original.write_text('keep')
        importing = self.root / '.sdxl.import'
        importing.symlink_to(self.weights)
        models = self.request('list')
        for key in ('flux', 'sdxl'):
            self.assertFalse(models[key]['damaged'])
            self.assertEqual(models[key]['partial'], 0)
            self.request('delete', key, error=True)
            self.request('import', key, source=str(self.project), error=True)
        self.assertTrue(self.request('import', source=str(self.project))['lama']['installed'])
        self.assertEqual(original.read_text(), 'keep')
        self.assertTrue(importing.is_symlink())
        self.assertEqual(self.source.read_bytes(), b'model')

    def test_delete_cleans_managed_partial_without_removing_added_contents(self):
        hub = self.server((200, {}, b'{'))
        self.models['flux']['flux/vae/config.json'] = self.asset(b'{}', hub.url)
        self.request('download', 'flux', token='test', error=True)
        stage = self.root / '.flux.partial'
        extra = stage / 'flux/vae/notes'
        extra.write_text('keep')
        unrelated = stage / 'photos'
        unrelated.mkdir()
        models = self.request('list')
        self.assertTrue(models['flux']['damaged'])
        self.assertEqual(models['flux']['partial'], 0)
        self.request('download', 'flux', token='test', error=True)
        self.assertFalse(self.request('delete', 'flux')['flux']['damaged'])
        self.assertFalse((stage / 'flux/vae/config.json').exists())
        self.assertEqual(extra.read_text(), 'keep')
        self.assertTrue(unrelated.is_dir())
        self.request('delete', 'flux', error=True)

    def test_repair_and_delete_do_not_remove_files_added_to_installation(self):
        self.request('import', source=str(self.weights))
        self.target.write_bytes(b'wrong')
        extra = self.target.parent / 'photo.png'
        extra.write_bytes(b'keep')
        self.request('import', source=str(self.weights), error=True)
        self.assertTrue(self.request('list')['lama']['damaged'])
        self.request('delete')
        self.assertFalse(self.target.exists())
        self.assertEqual(extra.read_bytes(), b'keep')

    def test_foreign_partial_does_not_prevent_deleting_installed_copy(self):
        self.request('import', source=str(self.weights))
        partial = self.root / '.lama.partial'
        partial.symlink_to(self.project)
        self.assertTrue(self.request('list')['lama']['installed'])
        self.assertFalse(self.request('delete')['lama']['installed'])
        self.assertTrue(partial.is_symlink())
        self.assertEqual(self.source.read_bytes(), b'model')

    def test_repair_replaces_damaged_weights_and_deletes_generated_flux_cache(self):
        vae = self.weights / 'flux/vae'
        vae.mkdir(parents=True)
        (vae / 'config.json').write_bytes(b'{}')
        (self.weights / 'flux_phase2.pth').write_bytes(b'abc')
        self.request('import', 'flux', source=str(self.weights))
        cache = self.root / 'flux/flux/prompt.safetensors'
        cache.write_bytes(b'generated')
        (self.root / 'flux/flux_phase2.pth').unlink()
        self.assertTrue(self.request('import', 'flux', source=str(self.weights))['flux']['installed'])
        self.assertFalse(cache.exists())

    def test_nested_link_in_partial_never_writes_outside_store(self):
        hub = self.server((200, {}, b'{'))
        self.models['flux']['flux/vae/config.json'] = self.asset(b'{}', hub.url)
        self.request('download', 'flux', token='test', error=True)
        partial, = self.root.rglob('config.json')
        partial.unlink()
        partial.parent.rmdir()
        partial.parent.symlink_to(self.weights)
        self.request('download', 'flux', token='test', error=True)
        self.assertFalse((self.weights / 'config.json').exists())
        self.request('delete', 'flux')
        self.assertEqual(self.source.read_bytes(), b'model')

    def test_interrupted_import_keeps_prior_download(self):
        hub = self.server((200, {}, b'mo'))
        self.models['lama']['big-lama.pt'] = self.asset(b'model', hub.url)
        self.request('download', error=True)
        self.source.write_bytes(b'wrong')
        self.request('import', source=str(self.project), error=True)
        self.assertEqual(self.request('list')['lama']['partial'], 2)

    def test_resume_short_download_and_delete_partial_only(self):
        server = self.server((200, {}, b'mo'), (206, {'Content-Range': 'bytes 2-4/5'}, b'del'), (200, {}, b'm'))
        self.models['lama']['big-lama.pt'] = self.asset(b'model', server.url)
        self.request('download', error=True)
        self.assertFalse(self.target.exists())
        self.assertEqual(self.request('list')['lama']['partial'], 2)
        self.assertTrue(self.request('download')['lama']['installed'])
        self.assertEqual(server.seen[1], ('bytes=2-', None))
        self.assertEqual(self.target.read_bytes(), b'model')
        self.request('delete')
        self.request('download', error=True)
        self.assertEqual(self.request('delete')['lama']['partial'], 0)
        self.assertEqual(self.source.read_bytes(), b'model')

    def test_resume_checks_only_remaining_space_before_contacting_server(self):
        server = self.server((200, {}, b'mo'), (206, {'Content-Range': 'bytes 2-4/5'}, b'del'))
        self.models['lama']['big-lama.pt'] = self.asset(b'model', server.url)
        self.request('download', error=True)
        with patch('library.shutil.disk_usage') as space:
            space.return_value.free = 2
            self.assertIn('free space', self.request('download', error=True))
            self.assertEqual(self.request('list')['lama']['partial'], 2)
            space.return_value.free = 3
            self.assertTrue(self.request('download')['lama']['installed'])
        self.assertEqual(server.seen, [(None, None), ('bytes=2-', None)])

    def test_failed_deletion_keeps_model_manageable(self):
        self.request('import', source=str(self.weights))
        unlink = Path.unlink

        def deny_weights(path, *args, **kwargs):
            if path == self.target:
                raise PermissionError()
            unlink(path, *args, **kwargs)

        with patch.object(Path, 'unlink', deny_weights):
            self.request('delete', error=True)
        self.assertTrue(self.request('list')['lama']['installed'])
        self.assertFalse(self.request('delete')['lama']['installed'])
        self.assertTrue(self.source.is_file())

    def test_rejects_wrong_range_then_restarts_on_full_response(self):
        server = self.server((200, {}, b'mo'), (206, {'Content-Range': 'bytes 1-4/5'}, b'odel'), (200, {}, b'model'))
        self.models['lama']['big-lama.pt'] = self.asset(b'model', server.url)
        self.request('download', error=True)
        self.request('download', error=True)
        self.assertEqual(self.request('list')['lama']['partial'], 2)
        self.request('download')
        self.assertEqual(self.target.read_bytes(), b'model')

    def test_corrupt_download_never_installs_or_poisons_next_attempt(self):
        server = self.server((200, {}, b'wrong'), (200, {}, b'model'))
        self.models['lama']['big-lama.pt'] = self.asset(b'model', server.url)
        self.request('download', error=True)
        self.assertFalse(self.target.exists())
        self.assertEqual(self.request('list')['lama']['partial'], 0)
        self.request('download')
        self.assertEqual(server.seen[-1], (None, None))

    def test_partial_cannot_overwrite_external_file_via_symlink_or_hard_link(self):
        server = self.server((200, {}, b'mo'))
        self.models['lama']['big-lama.pt'] = self.asset(b'model', server.url)
        self.request('download', error=True)
        partial, = self.root.rglob('big-lama.pt')
        partial.unlink()
        partial.symlink_to(self.source)
        self.request('download', error=True)
        partial.unlink()
        os.link(self.source, partial)
        self.request('import', source=str(self.project), error=True)
        self.assertEqual(self.source.read_bytes(), b'model')
        self.assertFalse(self.target.exists())

    def test_token_not_forwarded_to_redirect_or_included_in_errors(self):
        cdn = self.server((403, {}, b'hf_secret'))
        hub = self.server((302, {'Location': cdn.url + '/?signature=hf_secret'}, b''))
        self.enterContext(patch.object(library, 'FILL', hub.url))
        self.models['flux']['flux/vae/config.json'] = self.asset(b'{}', hub.url + '/config.json')
        message = self.request('download', 'flux', token='hf_secret', error=True)
        self.assertIn('Hugging Face', message)
        self.assertEqual(hub.seen, [(None, 'Bearer hf_secret')])
        self.assertEqual(cdn.seen, [(None, None)])
        self.assertNotIn('hf_secret', json.dumps(self.events))

    def test_cached_token_only_used_for_gated_files(self):
        hub = self.server((200, {}, b'{}'), (200, {}, b'abc'))
        self.enterContext(patch.object(library, 'FILL', hub.url + '/fill'))
        self.enterContext(patch.dict(os.environ, {'HF_TOKEN': 'hf_cached'}))
        self.models['flux']['flux/vae/config.json'] = self.asset(b'{}', hub.url + '/fill/config.json')
        self.models['flux']['flux_phase2.pth'] = self.asset(b'abc', hub.url + '/public')
        self.request('download', 'flux')
        self.assertEqual(hub.seen, [(None, 'Bearer hf_cached'), (None, None)])
