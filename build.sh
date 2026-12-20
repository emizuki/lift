#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

python=.venv/bin/python
runtime=$("$python" -c 'import sys; assert sys.version_info[:2] == (3,12); print(sys.base_prefix)')
packages=$("$python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
app=.build/Lift.app
resources=$app/Contents/Resources
interpreter=$resources/Python
flags=(-parse-as-library -swift-version 5 -target arm64-apple-macosx14.0)
mkdir -p "$app/Contents/MacOS" "$resources/Engine" "$interpreter/bin" "$interpreter/lib" .build/Lift.iconset
xcrun swiftc "${flags[@]}" -O Mac/*.swift -o "$app/Contents/MacOS/Lift"
cp Mac/Info.plist "$app/Contents/Info.plist"
xcrun swift Tools/Icon.swift .build/Lift.iconset
iconutil -c icns .build/Lift.iconset -o "$resources/Lift.icns"
cp engines.py erase.py flux.py library.py worker.py "$resources/Engine/"

# The uv standalone distribution resolves libpython relative to its executable.
cp "$runtime/bin/python3.12" "$interpreter/bin/"
cp "$runtime/lib/libpython3.12.dylib" "$interpreter/lib/"
stdlib=$interpreter/lib/python3.12
mkdir -p "$stdlib/site-packages"
/usr/bin/rsync -a --delete --exclude __pycache__ --exclude site-packages --exclude 'test/' \
    --exclude '_tkinter*' --exclude 'tkinter/' "$runtime/lib/python3.12/" "$stdlib/"
/usr/bin/rsync -a --delete --exclude __pycache__ --exclude '_virtualenv.*' "$packages/" "$stdlib/site-packages/"
codesign --force --sign - --timestamp=none "$app"
codesign --verify --deep --strict "$app"
printf 'Built %s/%s\n' "$PWD" "$app"

if [[ ${1:-} == --check ]]; then
    "$interpreter/bin/python3.12" -E -s -B -m unittest discover -s Tests -p 'test_*.py'
    xcrun swiftc "${flags[@]}" Mac/MaskCanvas.swift Tests/MaskChecks.swift -o .build/mask-checks
    .build/mask-checks
    xcrun swiftc "${flags[@]}" -D APP_CHECKS Mac/*.swift Tests/AppChecks.swift -o .build/app-checks
    .build/app-checks "$PWD/$app"
fi
