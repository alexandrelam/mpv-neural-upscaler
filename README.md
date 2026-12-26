# mpv-neural-upscaler

Real-time 2× neural video upscaling for mpv on Windows. The included Movie 2× shader runs directly in mpv with Vulkan. Tested on an AMD Radeon RX 6700 XT with 1080p SDR movies at 23.976 and 24 FPS.

## Quick start

1. Install a recent Windows build of [mpv](https://mpv.io/installation/) with Vulkan, Lua and gpu-next. Use Scoop or make mpv.exe available on PATH.
2. [Download the project](https://github.com/alexandrelam/mpv-neural-upscaler/archive/refs/heads/main.zip) and extract the ZIP, or clone this repository.
3. Launch a local movie as described below.

**Drag a movie onto `Watch in 4K.cmd`.** mpv starts full screen. You can also double-click the launcher, drop a video into the window and press **F**. Keep the launcher beside the **Player** folder. Those are the only two items needed for playback.

| Key | Action |
|---|---|
| Ctrl+U | Switch between the selected neural mode and Lanczos |
| Ctrl+D | Switch between Movie 2× and Detail, enabling neural upscaling |
| Ctrl+I | Show the active mode, window size, average GPU pass time and dropped frames |
| F / Space / Q | Toggle full screen, pause or quit |

Try **Ctrl+U** on a paused face or a building with fine lines. Use **Ctrl+D** for stronger local contrast. Detail can make compression and grain more prominent. If the drop counter keeps rising, switch to Lanczos. Close this instance and launch mpv normally to return to your usual settings.

The launcher uses Scoop mpv if installed, with a fallback to mpv.exe on PATH. It ignores user configuration and auto-loaded scripts, uses Vulkan with software video decoding, and keeps its shader cache under Player. It does not change file associations, edit mpv.conf or require Python, VapourSynth or an extra installation. Custom key bindings and resume history from your normal profile are deliberately excluded.

## Where it works

The target is 1080p SDR YUV film at 23.976 or 24 FPS on a UHD screen. The shader requires more than 1.3× enlargement on both axes. It predicts 2× brightness detail and leaves chroma scaling to mpv. It uses one frame at a time, so test fine moving textures for shimmer. The launcher defaults to ordinary scaling for detected PQ/HLG, video above 30.1 FPS or dimensions above 1920×1080. Manual overrides are possible. Ctrl+I shows whether a shader pass is actually running.

**Open [Compare.html](Compare.html)** in a browser to move a divider between eight methods and references on five film stills. [Comparison.png](Comparison.png) gives a quick overview. Keep the crops folder beside the HTML file.

## What the measurements support

On the RX 6700 XT, the compact model met both target frame rates in short local tests. **Lanczos retained a small lead in fidelity** on these five frames. The neural option is worth comparing on material you watch. A large improvement over Lanczos or equivalence to NVIDIA RTX Video Super Resolution has not been demonstrated.

| 1920×1080 → 3840×2160 | Tested frames | Reported drops | GPU pass time¹ |
|---|---:|---:|---:|
| Movie 2× · H.264 · 23.976 FPS | 720 | 0 | 7.52 ms |
| Movie 2× · H.264 · 24 FPS | 720 | 0 | 7.17 ms |
| Movie 2× · HEVC Main 10 · 24 FPS | 1,200 | 0 | 8.62 ms |

¹ Sum of mpv’s per-pass rolling averages at the last sample, including the final render. These values exclude decode and presentation. Playback was paced to a silent audio track in a hidden 4K window. The tests do not establish full-screen display pacing, real audio-device sync or stability across a feature-length film.

![Crops from Tears of Steel comparing Lanczos, Movie 2×, EfRLFN and the UHD reference](Comparison.png)

Adapted from [Tears of Steel](https://mango.blender.org/production/first-original-footage-frames-in-4k/) © Blender Foundation / mango.blender.org, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).

See [the lab notes](Lab/Results.md) for the original EfRLFN results, reproduction steps and credits.

## License

Original code and Movie 2× are available under the [MIT License](LICENSE). The EfRLFN conversion, FSRCNNX benchmarks and film comparison images retain their [separate licenses and credits](THIRD_PARTY.md).
