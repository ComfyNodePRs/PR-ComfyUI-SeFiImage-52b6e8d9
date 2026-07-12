# ComfyUI-SeFiImage

ComfyUI wrapper nodes for [SeFi-Image](https://github.com/jmliu206/SeFi-Image) —
a Semantic-First Diffusion text-to-image model family (1B / 2B / 5B; Base, RL,
Turbo variants).

## Nodes

- **SeFi-Image Loader** — picks a checkpoint (HF id), dtype and device, returns a
  `SEFI_PIPE`. Weights download from Hugging Face on first use.
- **SeFi-Image Sampler** — `SEFI_PIPE` + prompt + steps / guidance / width /
  height / seed → `IMAGE`.

Wire Loader → Sampler → SaveImage. For the Turbo checkpoints use ~4 steps and
guidance 1.0; for Base checkpoints raise the step count.

## Notes

- The upstream `sefi` inference package is not pip-installable, so this pack
  fetches its source (MIT) as a tarball on first use and adds it to `sys.path`.
- No CPU offload upstream: 1B/2B fit ~12 GB VRAM; 5B may OOM on 12 GB.

Wrapper: MIT. Model + `sefi` package: see the upstream repository.
