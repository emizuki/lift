#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."

identity=${1:?Expected a Developer ID Application identity or - for a local build}
app=.build/Lift.app
runtime=$app/Contents/Resources/Python
options=(--force --sign "$identity")
if [[ $identity == - ]]; then
    options+=(--timestamp=none)
else
    options+=(--options runtime --timestamp)
fi

# Resources are sealed as data by the outer signature. Sign each Mach-O explicitly,
# including Python extensions, vendored dylibs, and executables without a suffix.
find "$runtime" -type f \( -name '*.so' -o -name '*.dylib' -o -perm -100 \) -print0 |
    while IFS= read -r -d '' binary; do
        kind=$(/usr/bin/file -b "$binary")
        [[ $kind == Mach-O* ]] || continue
        codesign "${options[@]}" "$binary"
        codesign --verify --strict "$binary"
    done
codesign "${options[@]}" "$app"
codesign --verify --deep --strict "$app"

# Exercise library validation with the actual bundled interpreter, not the venv.
"$runtime/bin/python3.12" -I -B -c 'from diffusers import FluxTransformer2DModel, UNet2DConditionModel; import sentencepiece, torch'
