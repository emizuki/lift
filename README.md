# Lift

Lift removes objects from photos locally on Apple silicon Macs running macOS 14 or later. No photos leave your Mac.

[Download the latest release](https://github.com/emizuki/lift/releases/latest), unzip it, and drag `Lift.app` to Applications.

Open Lift and download a model. Brush over an object, click **Remove Object**, then press `\` to compare with the original. Export saves a new PNG at the original dimensions.

![Lift on macOS with a rowboat marked for removal and OSOR-SDXL selected](assets/lift.webp)

## Models

Open **Manage Models** (`⌘,`) to download, import, switch or delete models. Start with **OSOR-SDXL** for everyday edits, especially objects that cast shadows.

| Model | Download | Best for |
| --- | ---: | --- |
| [Big-LaMa](https://github.com/advimman/lama) | 206 MB | Small touch-ups on simple backgrounds |
| [OSOR-SDXL](https://huggingface.co/eerie-road/osor-sdxl) | 8.4 GB | Objects, shadows and reflections |
| [OSOR-FLUX](https://huggingface.co/QinmingZhou/OSOR) | 34.5 GB | Detailed fills at higher resolution |

[OSOR-FLUX is for non-commercial use](https://huggingface.co/QinmingZhou/OSOR#license). To download it, accept the [FLUX.1 Fill terms](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev) and provide a Hugging Face read token.

## Build

Install Xcode and [uv](https://docs.astral.sh/uv/), then run:

```sh
./build.sh --check
open .build/Lift.app
```

The build bundles Python and PyTorch from `uv.lock` and signs the app locally. The checks don't need model weights.

For the optional Metal test, run `uv run --locked prepare.py` to fetch Big-LaMa, OSOR-SDXL and [CORNE-Val](https://huggingface.co/datasets/QinmingZhou/CORNE-Val) samples (about 9 GB), then `./build.sh --check-gpu`.
