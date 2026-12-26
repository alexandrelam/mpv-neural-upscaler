# Licenses and credits

The [MIT license](LICENSE) covers the original player, Movie 2× and Detail shaders, student model, comparison viewer code and lab scripts. The following materials retain their own terms.

| Files | Source and terms |
|---|---|
| `Lab/EfRLFN-x2-1080p-fp16.onnx` | Conversion of the [EfRLFN 2× checkpoint](https://github.com/EvgeneyBogatyrev/EfRLFN) to a fixed-shape ONNX graph. Copyright © 2026 MSU Graphics & Media Lab. [MIT license and notice](Lab/EfRLFN-LICENSE.txt). |
| `Lab/fs8.glsl`, `Lab/fs16.glsl` | [FSRCNNX 1.1](https://github.com/igv/FSRCNN-TensorFlow/releases/tag/1.1), copyright © 2017–2021 igv. [LGPL-3.0-or-later](Lab/LGPL.txt). These source shaders are benchmark alternatives. The launcher does not use them. |
| `crops/*.png`, `Comparison.png` | [Tears of Steel original footage](https://mango.blender.org/production/first-original-footage-frames-in-4k/) © Blender Foundation / mango.blender.org, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). The images are cropped. Comparison variants were also downsampled, compressed, upscaled and assembled into a comparison sheet. |

Movie 2× was trained using EfRLFN predictions as part of its supervision. See [the experimental notes](Lab/Results.md) for the architecture, datasets and paper citation. No training photographs, source clips, player binaries or Python environment are distributed.
