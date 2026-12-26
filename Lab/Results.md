# EfRLFN and real-time playback on the RX 6700 XT

This report covers the original Movie 2× experiment. The launcher now starts in Vivid. See [the second experiment](Enhancement.md) for current performance, training and motion tests.

**Verdict.** At 24 FPS a frame has 41.67 ms. The official network took 2,361 ms with a straightforward DirectML graph and 195 ms with the fastest tile configuration tested. The included player instead runs a small two-pass model trained locally. It met the timing goal on all three short playback tests. Image quality is a closer call. Lanczos scored highest on the five reference comparisons.

## What was measured

Windows, Ryzen 5 5600X, Radeon RX 6700 XT, driver 32.0.21045.35002, 3840 × 2160 at 144 Hz. Vulkan identified the AMD adapter and driver 26.12.1. mpv v0.41.0-dev-g41f6a6450 with libplacebo 7.358.0. ONNX Runtime DirectML 1.24.4, Python 3.12.1, PyTorch 2.16.0 CPU, NumPy 2.5.5 and ONNX 1.24.0. No GPU clock locks or control of other desktop workloads.

The [paper](https://arxiv.org/html/2602.11339v2) uses 720p → 1440p for the main RTX 2080 protocol in section 12. Its separate FP16 ONNX test in section 5.2 used 480 × 360 input on an RTX A6000. The authors report a subjective preference for tuned EfRLFN over NVIDIA VSR on StreamSR. That is a different dataset and platform. This PC has no local RTX VSR comparison.

[Upstream code](https://github.com/EvgeneyBogatyrev/EfRLFN/tree/07dca7c79bdd6cd031c08aa5536f6277f2002e80) provides a single-image CUDA script and a 52-channel network with six residual blocks, tanh, pooled channel attention and pixel shuffle. Its official [2× checkpoint](https://drive.google.com/file/d/1VeoW94hN1X-8kxGXQSyR53YzRqF1htKQ/view) contains 487,010 parameters. SHA-256 is `fbfd1bb37973d2b8b53493c5b91c0ef106f74d200115250a8a025b8e6a121cb3`.

### Original network

The fixed-shape ONNX export uses the actual weights. The 1D attention filter is an equivalent 1 × 3 convolution. The packaged FP16 graph has RGB input [1,3,1080,1920] in [0,1] and unclamped RGB output [1,3,2160,3840]. Use the same channel order and clamp before display. Strict PyTorch loading and a comparison against the upstream network on its full 480 × 270 sample gave mean absolute error 0.000459 in FP16 and 0.000000154 in FP32, before clamping. The packaged ONNX reproduced the saved 8-bit canal output exactly.

| Input | FP16 mean | FP16 p95 | FP16 FPS | FP32 mean |
|---|---:|---:|---:|---:|
| 480 × 360 | 12.94 ms | 13.13 ms | 77.30 | 53.35 ms |
| 1280 × 720 | 555.76 ms | 572.47 ms | 1.80 | 1,267.80 ms |
| 1920 × 1080 | 2,360.71 ms | 2,367.70 ms | 0.42 | 2,809.60 ms |

[Sample times](pilot.json) include host input and output transfers in a synchronous batch-one run. Three warm-ups, ten samples at each shape with the same resized example, no decode or display. [DirectML](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html) used DXGI device 0, independently identified as the RX 6700 XT. CPU fallback was disabled. A repeat on a film frame measured 2,422 ms at 1080p. [DXGI measurements](residency.json) show 1,113 MiB local process usage against 11,474 MiB budget and 80 MiB non-local after inference. That is a snapshot, not peak memory.

Direct convolution alone would require about 2.01 trillion floating-point operations per frame. The 24 FPS rate of 48.34 TFLOPS exceeds [AMD’s 26.43 TFLOPS FP16 vector peak](https://www.amd.com/en/products/graphics/desktops/radeon/6000-series/amd-radeon-rx-6700-xt.html). Algorithms that reduce multiplication counts can change this comparison. The unusually steep latency curve and large gains from smaller tiles point to an inefficient large working set or backend kernel selection. The measurements do not identify a specific driver or cache bottleneck.

- Splitting global averages into two reductions measured [2,380 ms](pooled.json) at 1080p FP16. This change alone did not help.
- [Overlapping tiles](tiles.json) of 428 × 314, 20 per frame, produced a 195.06 ms mean and 195.96 ms p95 over 12 timed frames after two warm-ups. This includes stitching into host memory. Other tested sizes took 200 and 353 ms. Tile edges retain 22 pixels of context where available. Local attention averages differ from full-frame attention. On the canal frame the mean absolute deviation was 0.079 on a 0–255 scale, maximum 1.49.
- Even this approximation needs another 4.68× speedup before decode and display. A native fused convolution implementation would need substantial validation. A smaller network was the more practical experiment.
- [vs-mlrt](https://github.com/AmusementClub/vs-mlrt) offers inference through VapourSynth. This mpv build did not list a VapourSynth filter. The measured DirectML time already exceeds the budget without a player bridge, so the existing mpv was left intact. No vs-mlrt speed claim is made.

### Playback

[mpv](https://mpv.io/manual/master/) used gpu-next, Vulkan and a hidden native 3840 × 2160 parent window. A 120-frame excerpt from [Xiph’s Park Joy](https://media.xiph.org/video/derf/) was retimed from 50 FPS, encoded, repeated and muxed with silence. Each 30-second test contained 720 frames. The 50-second HEVC test contained 1,200. Audio used mpv’s null output. Other desktop activity varied. The first three rows used Vulkan decoding with EWA Lanczos chroma. The remaining rows used CPU decoding and bicubic_fast chroma. Changes in load preclude treating the differences as isolated decoder effects.

| Configuration | FPS | Observed video drops | Final GPU average¹ | Log |
|---|---:|---:|---:|---|
| Lanczos | 23.976 | 0 | 1.83 ms | [Log](timing/lanczos-movie.json) |
| FSRCNNX 16 | 23.976 | ≥449 | 81.22 ms | [Log](timing/fs16-movie.json) |
| FSRCNNX 8 | 23.976 | ≥31 | 21.54 ms | [Log](timing/fs8-movie.json) |
| FSRCNNX 8 | 23.976 | 60 | 26.91 ms | [Log](timing/cinema.json) |
| FSRCNNX 8 | 24 | 199 | 30.37 ms | [Log](timing/cinema24.json) |
| Movie 2× H.264 | 23.976 | 0 | 7.52 ms | [Log](timing/film.json) |
| Movie 2× H.264 | 24 | 0 | 7.17 ms | [Log](timing/film24.json) |
| Movie 2× HEVC 10-bit SDR | 24 | 0 | 8.62 ms | [Log](timing/hevc.json) |

¹ Sum of the last available rolling averages for fresh-frame GPU passes. These can hide spikes and exclude presentation, decoding and audio. Samples were taken every 250 ms, with a final unload sample added after the initial three runs. All Movie 2× samples showed the shader active and zero decoder drops. The [shortcut check](timing/controls.json) exercised both neural modes, status and Lanczos. A [launcher smoke test](timing/launch.json) used a path with spaces and redirected the window to the hidden test parent. Actual monitor presentation and audio-device sync remain untested.

### The compact model and quality

Movie 2× uses a 5 × 5 neighborhood of luma differences, two hidden layers of 32 and 16 ReLU units, a linear skip and four subpixel outputs. A second pass unpacks those outputs. Detail adds a bounded brightness correction and local contrast boost. No temporal history is used. The learned weights are embedded in GLSL.

Training used 160 crops from 16 stock Windows Theme A–D wallpapers, with a mixture of clean and H.264-compressed inputs. The target was 80% reference luma and 20% mean-corrected EfRLFN prediction. Training ran locally for 7,000 CPU optimizer steps. The five film frames were excluded. This is a small experiment with partial teacher supervision, not a reproduction of StreamSR training.

The [viewer](../Compare.html) uses five [original 4K stills](https://mango.blender.org/production/first-original-footage-frames-in-4k/) from Tears of Steel © Blender Foundation / mango.blender.org, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). Each 4096 × 2160 source was center-cropped to UHD, downsampled using Lanczos, encoded as a single H.264 4:2:0 BT.709 frame at QP 26 and upscaled. The full-frame EfRLFN path uses FFmpeg RGB conversion. Other candidates use mpv window captures. Color conversion, dithering and chroma differences can influence the comparison. The synthetic degradation, green screens, grain and small sample limit generalization to real movie encodes.

| Mean across 5 full UHD images | PSNR Y, dB ↑ | SSIM Y ↑ |
|---|---:|---:|
| Lanczos | 34.95 | 0.8134 |
| FSRCNNX 16 | 34.90 | 0.8129 |
| FSRCNNX 8 | 34.88 | 0.8127 |
| Movie 2× | 34.82 | 0.8120 |
| Movie 2× Detail | 34.75 | 0.8117 |
| Bicubic | 34.47 | 0.8070 |
| Full EfRLFN | 34.32 | 0.8102 |

[Per-image scores](quality.json) use BT.709 luma from RGB and non-overlapping 8 × 8 SSIM with population moments. Differences among the top methods are small. Inspect the goggles and beard for smoothing, and the window edges for ringing. Neither a static score nor these crops assess temporal stability.

## Reproduce on Windows

Playback only needs the launcher and Player folder. For research scripts, run PowerShell from the repository root with Git, Python 3.12, FFmpeg and mpv on PATH. The scripts use an ignored work folder. Set MPV_SR_WORK to point to a different local asset directory. Some scripts overwrite generated files and results.

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r Lab/requirements.txt
git clone https://github.com/EvgeneyBogatyrev/EfRLFN.git work/EfRLFN
git -C work/EfRLFN checkout 07dca7c79bdd6cd031c08aa5536f6277f2002e80
~~~

For DirectML benchmarking, download the official 2× checkpoint linked above to work/x2.pt. For quality tests, download the five original Blender JPEGs named in prepare.py to work. For playback, supply 1080p clips with audio named movie.mp4 (H.264 23.976), movie24.mp4 (H.264 24), movie10.mp4 (10-bit HEVC 24) and motion.mp4 (five seconds for controls). The included timing logs use the repeated Xiph excerpt described above. Keep playback tests under 60 seconds. Only run the commands for the tests you need.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -B Lab/benchmark.py --baseline --count 10 --tag repeat
& $py -B Lab/benchmark.py --count 6 --source work/A014C005_12051000000.jpg --tag repeat-pool
& $py -B Lab/probe.py
& $py -B Lab/prepare.py
& $py -B Lab/compare_model.py
& $py -B Lab/playtest.py shots newshots detailshots
& $py -B Lab/playtest.py restore-shots
& $py -B Lab/quality.py
& $py -B Lab/playtest.py film film24 hevc controls
```

New playback logs go to work. Use train.py and then export_shader.py to retrain and regenerate the shaders. A copy of the tested small model is in student.pt. The exporter uses the bundled Lab/student.pt when no locally trained work/student.pt exists. Training expects the original Windows wallpaper set described above and the upstream checkpoint.

**Credits.** Bogatyrev, Abud, Molodetskikh, Alutis and Vatolin, [Exploring Real-Time Super-Resolution: Benchmarking and Fine-Tuning for Streaming Content](https://proceedings.iclr.cc/paper_files/paper/2026/hash/34fd1a124705103a145451d88e6df231-Abstract-Conference.html), ICLR 2026. EfRLFN © MSU Graphics & Media Lab, [MIT](EfRLFN-LICENSE.txt). Unmodified [FSRCNNX 1.1 shaders](https://github.com/igv/FSRCNN-TensorFlow/releases/tag/1.1) © igv are provided for benchmarking under [LGPL 3.0 or later](LGPL.txt).
