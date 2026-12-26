# mpv-neural-upscaler

Real-time 1× compression cleanup and 2× neural video upscaling for mpv on Windows. The shaders run directly in mpv with Vulkan. Tested on an AMD Radeon RX 6700 XT with 1080p SDR clips at 23.976 and 24 FPS.

## Quick start

1. Install a recent Windows build of [mpv](https://mpv.io/installation/) with Vulkan, Lua and gpu-next. Use Scoop or make mpv.exe available on PATH.
2. [Download the project](https://github.com/alexandrelam/mpv-neural-upscaler/archive/refs/heads/main.zip) and extract the ZIP, or clone this repository.
3. Launch a local movie as described below.

**Drag a movie onto a launcher.** mpv starts full screen. You can also double-click a launcher, drop a video into the window and press **F**. Keep the launcher beside the **Player** folder. Those are the only two items needed for playback.

- **Restore 1x.cmd** starts with neural compression cleanup at the input resolution. Try this first on heavily compressed H.264. On a larger screen, ordinary mpv scaling follows cleanup.
- **Recurrent 1x.cmd** starts an experimental version that estimates local compression damage and uses previous restored frames. This launcher alone uses immediate Vulkan presentation, which may tear. For normal display synchronization, open **Restore 1x.cmd** and press **Ctrl+G**. Restore 1× remains the recommendation for films. [Compare models](Restore.html) · [Experiment](Lab/Recurrent.md)
- **Watch in 4K.cmd** starts with Vivid 2× for neural upscaling.

| Key | Action |
|---|---|
| Ctrl+U | Bypass the current shader or turn it back on. Use this for before and after |
| Ctrl+R | Switch between the selected 1× mode and the selected upscaler |
| Ctrl+G | Enter Recurrent 1× or switch between Recurrent and Restore 1× |
| Ctrl+T | Toggle experimental Temporal 2× and the previously selected model |
| Ctrl+D | Cycle Vivid → Crisp → Natural → Vivid, enabling neural upscaling |
| Ctrl+M | Switch between the new and original models. In the original set, Ctrl+D toggles Movie 2× and Detail |
| Ctrl+I | Show the active mode, window size, average GPU pass time and dropped frames |
| F / Space / Q | Toggle full screen, pause or quit |

**Restore 1×** corrects brightness artifacts on even-sized SDR YUV video up to 1920×1080, including native-size playback. It can soften texture and leaves chroma alone. The gains were small on the H.264 film sample and negligible on fast-moving foliage. The 10-bit HEVC sample lost fidelity. Use **Ctrl+U** to check your own video. [Compare six scenes](Restore.html) or open the [comparison sheet](Restore.png) and [benchmarks](Lab/Restore1x.md).

**Vivid** predicts stronger fine texture, which can include details absent from the source. Try **Crisp** for extra sharpening on soft transfers. It can exaggerate compression, halos and shimmer. Choose **Natural** for a more faithful rendition, especially on faces, grain or busy camera pans.

**Temporal 2×** uses motion estimates to combine the current frame with its predecessor. It adds a small amount of detail on controlled camera pans. Gains on the two real sequences were very small. Vivid looks sharper, while Natural measured higher fidelity overall. Press **Ctrl+T** to compare in motion. Ctrl+D and Ctrl+M leave temporal mode. [Measurements and limitations](Lab/Temporal.md).

Try **Ctrl+U** on a paused face or a building with fine lines. Resume playback to check motion. If the drop counter keeps rising, press **Ctrl+M** for the lighter original shader or **Ctrl+U** for Lanczos. Close this instance and launch mpv normally to return to your usual settings.

The launcher uses Scoop mpv if installed, with a fallback to mpv.exe on PATH. It ignores user configuration and auto-loaded scripts, uses Vulkan with software video decoding, and keeps its shader cache under Player. It does not change file associations, edit mpv.conf or require Python, VapourSynth or an extra installation. Custom key bindings and resume history from your normal profile are deliberately excluded.

## Where it works

The target is 1080p SDR YUV film at 23.976 or 24 FPS. The 2× shaders require more than 1.3× enlargement on both axes. They predict 2× brightness detail and leave chroma scaling to mpv. Temporal 2× and Recurrent 1× use frame history. Test fine moving textures for shimmer and trailing edges. The launchers default to ordinary scaling for detected PQ/HLG, video above 30.1 FPS or dimensions above 1920×1080. Ctrl+I shows whether a shader pass is actually running.

**Open [Compare.html](Compare.html)** locally in a browser for a before-and-after view of five film stills. The left side starts with the decoded **1080p input**, shown with each pixel repeated 2× in each direction. The right starts with **Vivid**. Choose **4K reference** to see the source before downscaling and compression, or **Lanczos** to see the launcher's standard scaling. [Comparison.png](Comparison.png) gives a quick overview. Keep the crops folder beside the HTML file.

Choose **Compare temporal reconstruction** in the viewer to inspect three simulated pans. **History off** uses the same network with the previous frame disabled. **Change ×16** exaggerates the difference to make small changes visible.

## What the measurements support

On the RX 6700 XT, **Vivid played 2,640 frames with zero reported drops** across the three tests below. It increased adjacent-pixel contrast by 24% over the original model on five film stills. Compression artifacts and noise can raise this measure too. Natural narrowly led the stills in reference fidelity. The original model scored higher on a separate short moving sequence. [Full results and tradeoffs](Lab/Enhancement.md).

| 1920×1080 → 3840×2160 | Tested frames | Reported drops | GPU pass time¹ |
|---|---:|---:|---:|
| Vivid · H.264 · 23.976 FPS | 720 | 0 | 19.40 ms |
| Vivid · H.264 · 24 FPS | 720 | 0 | 17.40 ms |
| Vivid · HEVC Main 10 · 24 FPS | 1,200 | 0 | 19.39 ms |
| Crisp · H.264 · 24 FPS | 720 | 1 | 23.09 ms |

¹ Sum of mpv’s per-pass rolling averages at the last sample, including the final render. These values exclude decode and presentation. Playback was paced to a silent audio track in a hidden 4K window. The tests do not establish full-screen display pacing, real audio-device sync or stability across a feature-length film.

![Crops from Tears of Steel comparing the 1080p input, Vivid, Crisp and the UHD reference](Comparison.png)

Adapted from [Tears of Steel](https://mango.blender.org/production/first-original-footage-frames-in-4k/) © Blender Foundation / mango.blender.org, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).

See [the lab notes](Lab/Results.md) for the original EfRLFN results, reproduction steps and credits.

## License

Original code and Movie 2× are available under the [MIT License](LICENSE). The EfRLFN conversion, FSRCNNX benchmarks and film comparison images retain their [separate licenses and credits](THIRD_PARTY.md).
