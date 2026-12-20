"""Lift's one-request JSON-lines model library. No inference runtime required."""
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import stat
import sys
import time
from typing import NamedTuple


class Asset(NamedTuple):
    size: int
    sha: str
    url: str


SDXL = 'https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1/resolve/115134f363124c53c7d878647567d04daf26e41e'
OSOR = 'https://huggingface.co/eerie-road/osor-sdxl/resolve/a14effb4aabab39cbcbefd7517d2af147ff4d283'
FLUX = 'https://huggingface.co/QinmingZhou/OSOR/resolve/9288156766b1df44e5f50fb697876a6f2fd8c062'
FILL_REPO = 'black-forest-labs/FLUX.1-Fill-dev'
FILL_REVISION = '7326a96224b2513681b5d97281c83af967926bb6'
FILL = f'https://huggingface.co/{FILL_REPO}/resolve/{FILL_REVISION}'
FILL_FILES = {
    'text_encoder/config.json': (561, '204a02c78f2a8de3da946187559681c77a688d2fa9db41e9b3b955ee644e5c72'),
    'text_encoder/model.safetensors': (246144352, '893d67a23f4693ed42cdab4cbad7fe3e727cf59609c40da28a46b5470f9ed082'),
    'text_encoder_2/config.json': (741, 'eb1bbf7f5b360baf88505d979fc02b47f7e82603639eb1835cdd2447b784cfb3'),
    'text_encoder_2/model-00001-of-00002.safetensors': (4994582224, 'ec87bffd1923e8b2774a6d240c922a41f6143081d52cf83b8fe39e9d838c893e'),
    'text_encoder_2/model-00002-of-00002.safetensors': (4530066360, 'a5640855b301fcdbceddfa90ae8066cd9414aff020552a201a255ecf2059da00'),
    'text_encoder_2/model.safetensors.index.json': (19885, '3bacec0f0cf392399d4a385908f67dd73df99c9e9cfee669f148858ba9fbdb0a'),
    'tokenizer/merges.txt': (524619, '9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a'),
    'tokenizer/special_tokens_map.json': (588, '2cdb3b8331a60c92fc1e55a13e9fd61fd2293c5a51275fdcccd62b780052530e'),
    'tokenizer/tokenizer_config.json': (705, '6bdcee9ccce2a16ca2b4c0c5ed00b42c50ea225f4472a8c4c1e963a2902c2881'),
    'tokenizer/vocab.json': (1059962, 'e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349'),
    'tokenizer_2/special_tokens_map.json': (2543, '7a1985a994c41886db38c719d2a3d2f40606663cc19d7c5d6a85d349320e06d2'),
    'tokenizer_2/spiece.model': (791656, 'd60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86'),
    'tokenizer_2/tokenizer.json': (2424235, 'f5dfec163765e18e270537fe896c49f5fad74db1525641d9b255a3008b999596'),
    'tokenizer_2/tokenizer_config.json': (20817, '1a3d2db64215ed77854dd4208aac5f8361c1b5471cabd19c0ef1472d1a895eb0'),
    'transformer/config.json': (393, 'd2fed8083b78160ed165899818f0f274f415c3bd188f6a85a8ba90e5ff733a5d'),
    'transformer/diffusion_pytorch_model-00001-of-00003.safetensors': (9985006384, '4cef6b166b2163ba9a01ccb68bf53054556852b69b32c0565dfe0741d28982d7'),
    'transformer/diffusion_pytorch_model-00002-of-00003.safetensors': (9949328904, 'cd99fdd45ac404a9c98c939bdc986647cd5160ca48b8e679e81d3d59c2b9a1e0'),
    'transformer/diffusion_pytorch_model-00003-of-00003.safetensors': (3870584832, 'ed878852603579083b4a4ea80544504faca9f42ebd41aaa103c3023ee2ebfbd5'),
    'transformer/diffusion_pytorch_model.safetensors.index.json': (121262, '9717b32f6bc87a97e4c68fd5dd0c9e5088e4c33cad4ac90414ae9f9e8b7a89b3'),
    'vae/config.json': (774, 'cf221e3f010a878b61ce41922fc875696cc0c8151004988a765396a9246262c3'),
    'vae/diffusion_pytorch_model.safetensors': (335306212, '8c717328c8ad41faab2ccfd52ae17332505c6833cf176aad56e7b58f2c4d4c94'),
}
MODELS = {
    'lama': {
        'big-lama.pt': Asset(205669692, '344c77bbcb158f17dd143070d1e789f38a66c04202311ae3a258ef66667a9ea9',
                             'https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt'),
    },
    'sdxl': {
        'unet.json': Asset(1932, 'aaedf41fbcb29d2d8725241413b8525bd97005dea3f86d8056199469032537e9', f'{SDXL}/unet/config.json'),
        'vae.json': Asset(659, 'b822341e6125efedebffb8e3f35e7288aab06bb4c49853d50a16964bf104a727', f'{SDXL}/vae/config.json'),
        'scheduler.json': Asset(479, 'a8e9a8517e8739938ea85819012bad195d41ccb3e11e2501cf196da64099b1f6', f'{SDXL}/scheduler/scheduler_config.json'),
        'unet.safetensors': Asset(5135178560, '6470840731e98cc16713ddf3ac7ee458c9fdbcb881a98c6727cd4a938f227d3f',
                                  f'{SDXL}/unet/diffusion_pytorch_model.fp16.safetensors'),
        'vae.safetensors': Asset(167335338, '4ad62825e5c8b31eefb77355ba6693785619bf7d669d9b1a6fd9f19dec6d65b3',
                                 f'{SDXL}/vae/diffusion_pytorch_model.fp16.safetensors'),
        'prompt.safetensors': Asset(636136, '93bc3ef2fe9e1616c164450aa58f9f34ba23569215722158d83a3fb5ad157e50',
                                    f'{OSOR}/fixed_prompt_embeds.safetensors'),
        'phase2.safetensors': Asset(3111950972, 'fff6bea76360666f1233dbf74840f45a438140f2c0f093365ef017ebd7a457ff',
                                    f'{OSOR}/sdxlinpainting_phase2.safetensors'),
    },
    'flux': {
        **{f'flux/{name}': Asset(size, sha, f'{FILL}/{name}') for name, (size, sha) in FILL_FILES.items()},
        'flux_phase2.pth': Asset(598728788, 'de3d70b35b48ca1529954474e315a3c3b3b6fb22318bfbc1853b3a61d223b307',
                                 f'{FLUX}/osor-fluxfill/weights/fluxfill_phase2.pth'),
    },
}

CHUNK = 1024 * 1024
RECEIPT = '.lift-model'
ACCESS = (f'Accept the FLUX terms at https://huggingface.co/{FILL_REPO}, then provide a Hugging Face '
          'read token with access to gated models or sign in with hf auth login.')


class LibraryError(Exception):
    """Messages safe to show without exposing request data or signed URLs."""


def emit(event, **data):
    print(json.dumps(dict(event=event, **data)), flush=True)


def valid_root(root):
    if not root.is_absolute() or not root.name or '..' in root.parts or root.is_symlink():
        return False
    # macOS exposes its temporary directories through these system aliases.
    aliases = (Path('/tmp'), Path('/var')) if sys.platform == 'darwin' else ()
    return not any(parent.is_symlink() and parent not in aliases for parent in root.parents)


def managed(folder):
    if folder.is_symlink():
        raise LibraryError(f'{folder.name} is a symbolic link. Move it out of the model library first.')
    if not folder.exists():
        return False
    marker = folder / RECEIPT
    # A cancelled transfer can leave a new, still-empty staging directory.
    if folder.name.startswith('.') and folder.is_dir() and not any(folder.iterdir()):
        return True
    if not folder.is_dir() or not marker.is_file() or marker.is_symlink() or marker.stat().st_nlink != 1:
        raise LibraryError(f'Lift does not manage {folder.name}. Move it out of the model library first.')
    return True


def _entries(folder, model):
    """Walk only model directories, children first. Never descend into a link or a foreign directory."""
    assets = MODELS[model]
    directories = {str(parent) for name in assets for parent in Path(name).parents if parent.name}

    def visit(directory):
        for path in directory.iterdir():
            name = str(path.relative_to(folder))
            if name == RECEIPT:
                continue
            info = path.lstat()
            if stat.S_ISDIR(info.st_mode):
                owned = name in directories
                if owned:
                    yield from visit(path)
            else:
                cache = model == 'flux' and folder.name == model and name == 'flux/prompt.safetensors'
                # Finder creates metadata inside model folders opened via Show in Finder.
                owned = (name in assets or cache or path.name == '.DS_Store') and stat.S_ISREG(info.st_mode)
                if stat.S_ISLNK(info.st_mode):
                    owned = name in assets or cache or name in directories
            yield name, info, owned

    yield from visit(folder)


def _unexpected(folder):
    return LibraryError(f'There are other files in {folder.name}. Move them out of the model library first.')


def remove(folder, model, *, preserve_extra=False):
    if not managed(folder):
        return False
    entries = []
    for name, info, owned in _entries(folder, model):
        if owned:
            entries.append((name, info))
        elif not preserve_extra:
            raise _unexpected(folder)
    # Never recursively remove a tree. Explicit deletion can reclaim Lift's
    # files while leaving anything the user added, including empty folders.
    for name, info in entries:
        path = folder / name
        if not stat.S_ISDIR(info.st_mode):
            path.unlink()
        elif not any(path.iterdir()):
            path.rmdir()
    # Keep ownership verifiable if an interrupted delete leaves files behind.
    (folder / RECEIPT).unlink(missing_ok=True)
    if not any(folder.iterdir()):
        folder.rmdir()
    return True


def files(folder, model):
    """Reject links before touching any child, including partially downloaded files."""
    result = {}
    for name, info, owned in _entries(folder, model):
        if not owned and folder.name != model:
            raise _unexpected(folder)
        if stat.S_ISDIR(info.st_mode):
            continue
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise LibraryError('Unsafe link or special file in the model library.')
        if name in MODELS[model]:
            result[name] = info
    return result


def receipt(model, entries):
    # Bind verified hashes to file identity and change times; listing must not rehash 43 GB.
    records = {}
    for name, asset in MODELS[model].items():
        info = entries.get(name)
        if not info or info.st_size != asset.size:
            return None
        records[name] = (asset.sha, info.st_ino, info.st_mtime_ns, info.st_ctime_ns)
    return json.dumps(records, sort_keys=True).encode()


def installed(root, model):
    if model not in MODELS or not valid_root(root):
        return False
    folder = root / model
    try:
        if not managed(folder):
            return False
        expected = receipt(model, files(folder, model))
        marker = folder / RECEIPT
        return expected is not None and marker.stat().st_size == len(expected) and marker.read_bytes() == expected
    except (OSError, LibraryError):
        return False


def status(root, model, cleanup=False):
    assets = MODELS[model]
    partial = 0
    ready = installed(root, model)
    try:
        damaged = not ready and managed(root / model)
    except (OSError, LibraryError):
        damaged = False  # Don't offer deletion of foreign folders or symlinks.
    for suffix in ('partial', 'import'):
        stage = root / f'.{model}.{suffix}'
        try:
            if not managed(stage):
                continue
        except (OSError, LibraryError):
            continue  # An unrelated entry must not disable the entire library.
        try:
            if suffix == 'partial':
                partial = sum(min(info.st_size, assets[name].size) for name, info in files(stage, model).items())
            if cleanup and (suffix == 'import' or not partial):
                remove(stage, model)
        except (OSError, LibraryError):
            # A managed but unsafe transfer can be deleted, not resumed.
            damaged = not ready
    return dict(id=model, installed=ready, damaged=damaged, bytes=sum(a.size for a in assets.values()), partial=partial)


def clone(source, target):
    if sys.platform == 'darwin':
        import ctypes
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.clonefile(os.fsencode(source), os.fsencode(target), 0) == 0:
            return True
        code = ctypes.get_errno()
        if code not in (errno.EXDEV, errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS):
            raise OSError(code, os.strerror(code))
    return False


def chunks(stream):
    while chunk := stream.read(CHUNK):
        yield chunk


def require_space(folder, needed):
    if needed > shutil.disk_usage(folder).free:
        raise LibraryError('Not enough free space for this model. Free up storage and try again.')


def transfer(path, name, asset, source, session, token, progress):
    digest = hashlib.sha256()
    offset = 0

    def consume(data, output=None):
        nonlocal offset
        for chunk in data:
            offset += len(chunk)
            if offset > asset.size:
                path.unlink(missing_ok=True)
                raise LibraryError(f'Unexpected file size for {name}.')
            if output is not None:
                output.write(chunk)
            digest.update(chunk)
            progress(offset, name)

    path.parent.mkdir(parents=True, exist_ok=True)
    if source:
        original = source / name
        if not original.is_file() or original.stat().st_size != asset.size:
            raise LibraryError(f'Missing or incomplete {name}. Select the weights folder or its project folder.')
        if not clone(original.resolve(), path):
            require_space(path.parent, asset.size)
            with original.open('rb') as src, path.open('xb') as dst:
                consume(chunks(src), dst)
    if not offset and path.exists():
        with path.open('rb') as existing:
            consume(chunks(existing))
    if not source and offset < asset.size:
        headers = {'Accept-Encoding': 'identity'}
        gated = asset.url.startswith(FILL + '/')
        if gated:
            if not token:
                raise LibraryError(ACCESS)
            headers['Authorization'] = 'Bearer ' + token
        if offset:
            headers['Range'] = f'bytes={offset}-'
        with session.get(asset.url, headers=headers, stream=True, timeout=(15, 60)) as response:
            if response.status_code == 200:
                offset = 0
                digest = hashlib.sha256()
            elif response.status_code == 206:
                if response.headers.get('Content-Range') != f'bytes {offset}-{asset.size - 1}/{asset.size}':
                    raise LibraryError(f'Invalid server range for {name}. Please try again.')
            elif gated and response.status_code in (401, 403):
                raise LibraryError(ACCESS)
            else:
                raise LibraryError(f'Could not download {name} (HTTP {response.status_code}).')
            # Only open for writing after the response is validated. Never truncate a link.
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, 'ab') as output:
                info = os.fstat(fd)
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or (offset and info.st_size != offset):
                    raise LibraryError('The download file changed. Delete the partial download and try again.')
                if not offset:
                    output.truncate(0)
                consume(response.iter_content(CHUNK), output)
    if offset != asset.size:
        raise LibraryError(f'Incomplete transfer of {name}. Try again to resume.')
    if digest.hexdigest() != asset.sha:
        path.unlink()
        raise LibraryError(f'Checksum mismatch for {name}. Use the original weights or download again.')


def install(root, model, source, session=None, token=None):
    folder = root / model
    partial = root / f'.{model}.partial'
    stage = root / f'.{model}.import' if source else partial
    if managed(folder):
        if installed(root, model):
            return
        if any(not owned for _, _, owned in _entries(folder, model)):
            raise _unexpected(folder)
    existing = files(partial, model) if managed(partial) else {}
    stage.mkdir(mode=0o700, exist_ok=True)
    if not (stage / RECEIPT).exists():
        (stage / RECEIPT).touch(exist_ok=False)
    assets = MODELS[model]
    total = sum(a.size for a in assets.values())
    if not source:
        saved = sum(min(info.st_size, assets[name].size) for name, info in existing.items())
        require_space(stage, total - saved)
    completed = 0
    last = 0

    def progress(offset, name):
        nonlocal last
        now = time.monotonic()
        if now - last >= 0.1 and completed + offset < total:
            last = now
            emit('progress', completed=completed + offset, total=total, file=name)

    verified = {}
    for name, asset in assets.items():
        progress(0, name)
        transfer(stage / name, name, asset, source, session, token, progress)
        verified[name] = (stage / name).lstat()
        completed += asset.size
    record = receipt(model, verified)
    if not record or record != receipt(model, files(stage, model)):
        raise LibraryError('The model changed during installation. Try again.')
    (stage / RECEIPT).write_bytes(record)
    remove(folder, model)
    stage.rename(folder)
    if source:
        remove(partial, model)
    emit('progress', completed=total, total=total, file=name)


def download(root, model, token):
    import requests
    if model == 'flux' and not token:
        from huggingface_hub import get_token
        token = get_token()
    if token and (not token.isascii() or not token.isprintable()):
        raise LibraryError(ACCESS)
    try:
        with requests.Session() as session:
            # Keep .netrc from overriding bearer auth; Requests strips it on cross-host redirects.
            session.trust_env = False
            install(root, model, None, session, token)
    except requests.RequestException:
        raise LibraryError('Download interrupted. Check your connection and try again to resume.') from None


def handle(request):
    if not isinstance(request, dict) or not isinstance(request.get('root'), str):
        raise LibraryError('Choose a model library folder.')
    root = Path(request['root'])
    if not valid_root(root):
        raise LibraryError('Choose an absolute model library path without links or traversal.')
    action, model = request.get('action'), request.get('model')
    if action != 'list' and (not isinstance(model, str) or model not in MODELS):
        raise LibraryError('Unknown model.')
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(root, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if action == 'list':
                return [status(root, key) for key in MODELS]
            raise
        if action == 'list':
            return [status(root, key, cleanup=True) for key in MODELS]

        importing = root / f'.{model}.import'
        if action == 'delete':
            removed = False
            foreign = None
            for folder in (root / model, root / f'.{model}.partial', importing):
                try:
                    removed |= remove(folder, model, preserve_extra=True)
                except LibraryError as exc:
                    foreign = exc
            if foreign and not removed:
                raise foreign
        elif action == 'import':
            if not isinstance(request.get('source'), str) or not request['source']:
                raise LibraryError('Choose the weights folder or its project folder.')
            source = Path(request['source'])
            if not source.is_dir():
                raise LibraryError('Choose an existing weights folder or its project folder.')
            if (source / 'weights').is_dir():
                source /= 'weights'
            source = source.resolve(strict=True)
            store = root.resolve()
            if source.is_relative_to(store) or store.is_relative_to(source):
                raise LibraryError('Import weights from outside the model library.')
            remove(importing, model)
            try:
                install(root, model, source)
            finally:
                remove(importing, model)
        elif action == 'download':
            token = request.get('token') or ''
            if not isinstance(token, str):
                raise LibraryError(ACCESS)
            download(root, model, token.strip())
        else:
            raise LibraryError('Unknown library action.')
        return [status(root, key) for key in MODELS]
    finally:
        os.close(fd)


def main():
    try:
        emit('done', models=handle(json.loads(sys.stdin.readline())))
        return 0
    except LibraryError as exc:
        message = str(exc)
    except BlockingIOError:
        message = 'Another library operation is in progress. Try again shortly.'
    except OSError as exc:
        if exc.errno == errno.ENOSPC:
            message = 'Not enough free space for this model.'
        else:
            message = 'Cannot access model files. Check folder permissions and available disk space.'
    except ValueError:
        message = 'Invalid library request.'
    emit('error', message=message)
    return 1


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))
    sys.exit(main())
