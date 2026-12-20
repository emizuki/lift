#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

check=${1:-}
if [[ $# -gt 1 || ( -n $check && $check != --check && $check != --check-gpu ) ]]; then
    echo "Usage: $0 [--check | --check-gpu]" >&2
    exit 2
fi
if [[ $(uname -sm) != 'Darwin arm64' ]]; then
    echo 'Build Lift on an Apple silicon Mac, outside Rosetta.' >&2
    exit 1
fi

# The standalone interpreter provided by uv resolves libpython relative to its executable.
UV_PROJECT_ENVIRONMENT=.venv uv sync --locked --managed-python --no-dev --no-build
python=.venv/bin/python
runtime=$("$python" -I -c 'import sys; print(sys.base_prefix)')
packages=$("$python" -I -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
app=.build/Lift.app
resources=$app/Contents/Resources
interpreter=$resources/Python
stdlib=$interpreter/lib/python3.12
flags=(-parse-as-library -swift-version 5 -target arm64-apple-macosx14.0)

# Don't ship stale libraries, model files or previous signatures on incremental builds.
rm -rf -- "$app"
mkdir -p "$app/Contents/MacOS" "$resources/Engine" "$interpreter/bin" "$stdlib/site-packages" .build/Lift.iconset
xcrun swiftc "${flags[@]}" -O Mac/*.swift -o "$app/Contents/MacOS/Lift"
plist=$app/Contents/Info.plist
cp Mac/Info.plist "$plist"
if [[ -n ${LIFT_VERSION:-} ]]; then plutil -replace CFBundleShortVersionString -string "$LIFT_VERSION" "$plist"; fi
if [[ -n ${LIFT_BUILD:-} ]]; then plutil -replace CFBundleVersion -string "$LIFT_BUILD" "$plist"; fi
xcrun swift Tools/Icon.swift .build/Lift.iconset
iconutil -c icns .build/Lift.iconset -o "$resources/Lift.icns"
cp engines.py erase.py flux.py library.py worker.py "$resources/Engine/"
cp "$runtime/bin/python3.12" "$interpreter/bin/"
cp "$runtime/lib/libpython3.12.dylib" "$interpreter/lib/"
/usr/bin/rsync -a --exclude __pycache__ --exclude site-packages --exclude 'test/' \
    --exclude '_tkinter*' --exclude 'tkinter/' --exclude 'ensurepip/' "$runtime/lib/python3.12/" "$stdlib/"
/usr/bin/rsync -a --exclude __pycache__ --exclude '_virtualenv.*' --exclude '/setuptools/*.exe' \
    --exclude '/torch/include/' --exclude '/torch/bin/protoc*' "$packages/" "$stdlib/site-packages/"

bash Tools/sign.sh -
printf 'Built %s/%s\n' "$PWD" "$app"

if [[ -n $check ]]; then
    root=$PWD
    bundled="$root/$interpreter/bin/python3.12"
    (
        cd "$resources/Engine"
        "$bundled" -E -s -B -m unittest discover -s "$root/Tests" -p 'test_*.py'
    )
    xcrun swiftc "${flags[@]}" Mac/MaskCanvas.swift Tests/MaskChecks.swift -o .build/mask-checks
    .build/mask-checks
    xcrun swiftc "${flags[@]}" -D APP_CHECKS Mac/*.swift Tests/AppChecks.swift -o .build/app-checks
    .build/app-checks "$PWD/$app"
    if [[ $check == --check-gpu ]]; then
        .build/app-checks "$PWD/$app" --gpu
    fi
fi
