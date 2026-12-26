# Licenses and credits

The [MIT license](LICENSE) covers the original player, Movie 2×, Detail, Natural, Vivid and Crisp shaders, locally trained models, comparison viewer code and lab scripts. The following materials retain their own terms.

| Files | Source and terms |
|---|---|
| `Lab/EfRLFN-x2-1080p-fp16.onnx` | Conversion of the [EfRLFN 2× checkpoint](https://github.com/EvgeneyBogatyrev/EfRLFN) to a fixed-shape ONNX graph. Copyright © 2026 MSU Graphics & Media Lab. [MIT license and notice](Lab/EfRLFN-LICENSE.txt). |
| `Lab/fs8.glsl`, `Lab/fs16.glsl` | [FSRCNNX 1.1](https://github.com/igv/FSRCNN-TensorFlow/releases/tag/1.1), copyright © 2017–2021 igv. [LGPL-3.0-or-later](Lab/LGPL.txt). These source shaders are benchmark alternatives. The launcher does not use them. |
| `crops/*.png`, `Comparison.png` | [Tears of Steel original footage](https://mango.blender.org/production/first-original-footage-frames-in-4k/) © Blender Foundation / mango.blender.org, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). The images are cropped. Comparison variants were also downsampled, compressed, upscaled and assembled into a comparison sheet. |
| `crops/restore/*.png`, `Restore.png`, `Recurrent.png` | [Tears of Steel](https://mango.blender.org/) © Blender Foundation / mango.blender.org, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). Video from [Xiph](https://media.xiph.org/tearsofsteel/). Adaptations include crops, recompression, deblocking, neural restoration, amplified differences and comparison sheets. |

Restore 1× and Recurrent 1× code, shaders and locally trained weights use the [MIT license](LICENSE). Training included different frames from the credited film, Windows wallpaper crops, generated geometry and the three SVT training clips listed below. No movie files or soundtracks are distributed.

Movie 2× was trained using EfRLFN predictions as part of its supervision. See [the experimental notes](Lab/Results.md) for the architecture, datasets and paper citation. No training photographs, source clips, player binaries or Python environment are distributed.

Natural and Vivid were trained separately on Windows wallpaper crops, generated geometry and luma patches from the first UHD frames of Crowd Run, Ducks Take Off and In To Tree. Old Town Cross and Park Joy were used for testing. These SVT Multi Format test sequences are available through the [Xiph video test media collection](https://media.xiph.org/video/derf/). See [training notes and scores](Lab/Enhancement.md).

Temporal 2× and its locally trained weights are also covered by the [MIT license](LICENSE). Training used the same three SVT training clips (six frames each), wallpaper crops and generated geometry. The pan crops use the credited Tears of Steel images above with simulated horizontal shifts, encoding, reconstruction and amplified pixel differences. See the [temporal experiment](Lab/Temporal.md).
