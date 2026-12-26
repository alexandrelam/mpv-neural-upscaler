# Natural, Vivid and Crisp

**Vivid is the default for a more detailed look.** Natural is the better choice when matching the original is important. Crisp pushes the effect further and is experimental. Use Ctrl+D to cycle through them, Ctrl+U for Lanczos or Ctrl+M for the original model.

The shaders infer four new luma samples per input pixel. A highlight on a wire, a fold of fabric or a strand of hair may be plausible and still be incorrect. The network has no context outside its local patch and cannot reliably reconstruct unreadable writing or entire objects. It processes frames independently. Game upscalers such as [FSR 4](https://gpuopen.com/manuals/fsr_sdk/techniques/super-resolution-ml/) take rendering inputs including scene depth, camera jitter and motion vectors. This mpv path sees decoded video planes. No game SDK, frame generation or temporal reprojection is used.

## Playback on the Radeon RX 6700 XT

Same hidden UHD Vulkan window, null audio, retimed Park Joy excerpt and software decoding as in [the first experiment](Results.md). The three Vivid 1080p runs used the shader directly. The widescreen and Natural 24 FPS tests also loaded the launcher’s Lua script. Desktop load varied, including concurrent CPU image analysis. Each row is one run.

| Mode and source | FPS | Frames | Drops | Final GPU average | Log |
|---|---:|---:|---:|---:|---|
| Vivid · H.264 | 23.976 | 720 | 0 | 19.40 ms | [Log](timing/vivid-23976.json) |
| Vivid · H.264 | 24 | 720 | 0 | 17.40 ms | [Log](timing/vivid-24.json) |
| Vivid · HEVC Main 10 SDR | 24 | 1,200 | 0 | 19.39 ms | [Log](timing/vivid-hevc.json) |
| Vivid · 1920×800 H.264 | 24 | 360 | 0 | 16.53 ms | [Log](timing/vivid-scope.json) |
| Natural · H.264 | 24 | 720 | 0 | 21.10 ms | [Log](timing/natural-24.json) |
| Crisp · H.264 | 24 | 720 | 1 | 23.09 ms | [Log](timing/crisp-24.json) |

The last column of measurements sums mpv’s final rolling GPU pass averages. Averages can hide spikes and exclude decoding, audio and presentation. The original model used 7.17 ms in its earlier H.264 24 FPS run. The new models spend more GPU time on quality. In separate five-second 23.976 FPS runs [Natural](timing/natural-speed.json) dropped zero frames and [Crisp](timing/crisp-speed.json) dropped one. [Mode switching](timing/modern-keys.json) exercised all five shaders and Lanczos. A [launcher check](timing/vivid-launch.json) passed with spaces in the filename and test window redirection. Physical monitor pacing, real audio sync and feature-length stability remain untested.

## Fidelity and texture

Mean of five full UHD Tears of Steel comparisons, using the [same QP 26 protocol](Results.md). These are development comparisons, excluded from training but inspected during model selection. [Per-image scores](quality.json) and [gradient measurements](validation.json) are included.

The [before-and-after viewer](../Compare.html) starts with the decoded 1080p input on the left and Vivid on the right. The input baseline (`lr`) repeats each FFmpeg-decoded RGB pixel in a 2×2 square before cropping or scoring. This preserves the input pixels and aligns them with the UHD output. FFmpeg and mpv can differ slightly in color conversion. For playback with the shader disabled, use the Lanczos comparison. The 4K reference is the source before downscaling and encoding.

| Method | PSNR Y ↑ | SSIM Y ↑ | RMS gradient |
|---|---:|---:|---:|
| 1080p input · repeated pixels | 33.707 | 0.80166 | — |
| Movie 2× | 34.815 | 0.81195 | 2.92 |
| Lanczos | 34.953 | 0.81343 | 2.85 |
| Natural | 34.993 | 0.81368 | 2.92 |
| Vivid | 34.527 | 0.80966 | 3.62 |
| Crisp | 33.568 | 0.79957 | 4.58 |
| Original UHD | — | — | 6.82 |

RMS gradient is the root mean square of horizontal and vertical differences between adjacent luma samples in 8-bit units. Vivid raised it by 24% over Movie 2× and Crisp by 57%. Both sharp edges and unwanted noise raise it. On the canal still Crisp exceeded the reference gradient (9.79 versus 8.17). Natural improved PSNR over Lanczos on all five stills, with only 0.04 dB mean advantage. The original model’s average luma bias of +0.56 fell to −0.11 in Natural.

### Motion check

The first 12 UHD frames of SVT Old Town Cross were downscaled to 1080p with Lanczos, H.264 encoded at QP 24 with inter-frame coding and stepped through mpv at native timestamps. Shader selection was forced for this 50 FPS source. This test measures quality only. Each mpv window capture was converted to BT.709 luma and compared with the source Y plane expanded from video range. Color conversion and clipping affect results.

| Method | PSNR Y ↑ | RMS gradient | Frame-change error ↓ |
|---|---:|---:|---:|
| Movie 2× | 30.95 | 4.29 | 9.51 |
| Lanczos | 30.70 | 4.21 | 9.52 |
| Natural | 30.76 | 4.29 | 9.51 |
| Vivid | 30.31 | 5.37 | 9.90 |
| Crisp | 29.38 | 6.81 | 10.76 |

Frame-change error averages the 11 RMSEs between output and reference frame differences at fixed pixel coordinates. It includes errors on moving edges, texture and noise. It cannot isolate flicker. Vivid increased this error by about 4% over Movie 2×. Crisp increased it by 13%. These 0.24 seconds of footage cannot establish temporal stability across a film.

## How the models were built

- **Natural** uses 48 luma differences from a 7×7 neighborhood, 64, 64 and 32 ReLU units, a trainable skip initialized with Lanczos and four output phases. It has 9,696 parameters. Local RMS normalization reduces sensitivity to contrast. The exporter folds the positive normalization scale into the biases and subtracts the response to a constant input. A second pass unpacks four values into a 2×2 square.
- **Training** started from scratch on 240 Windows wallpaper crops and 48 synthetic edge patterns. FFmpeg supplied actual decoded luma using two resampling kernels and H.264 QP 17–29. A smaller 48/24 version struggled with fine architecture. The larger model trained for 22,000 steps, followed by 8,500 updates on 8×8 output blocks from three SVT UHD frames, mixed with the earlier data. No EfRLFN teacher was used for these models.
- **Vivid** adds 7,500 updates. An early experiment matching all high frequencies produced a visible two-pixel pattern on smooth surfaces. The final loss targets a narrower band of 8×8 DCT magnitudes, adds bounded local contrast to training targets and penalizes differences in mean error between subpixel phases. This can encourage invented detail without adding random grain.
- **Crisp** uses Vivid’s weights and adds adaptive sharpening across one- and two-pixel distances during unpacking. It reduces the boost in flat regions and limits its amplitude.

## Reproduce

Use the [Windows environment and media setup](Results.md) from the first experiment. From the repository root, set `$py` to the research environment’s python.exe. The default scratch directory is work. If using MPV_SR_WORK, adapt the FFmpeg paths below. To regenerate bundled shaders or run playback, training assets are unnecessary.

~~~powershell
& $py -B Lab/export_restore.py
& $py -B Lab/playtest.py vivid modern-keys
& $py -B Lab/playtest.py restore-shots
& $py -B Lab/quality.py
~~~

For training and motion validation, obtain [SVT UHD test material from Xiph](https://media.xiph.org/video/derf/). Save the first complete frame including the Y4M header of each of crowd_run_2160p50.y4m, ducks_take_off_2160p50.y4m and in_to_tree_2160p50.y4m under work, dropping the _2160p50 suffix. For old_town_cross_2160p50.y4m save 12 complete frames as old_town_cross.y4m. Only the street clip is needed for motion validation. The wallpaper set is the same as in the original experiment. Training writes checkpoints under work. Named exports write test shaders there and leave Player intact.

~~~powershell
& $py -B Lab/pairs.py
& $py -B Lab/restore.py --name deep --width 64 --depth 3 --steps 22000
& $py -B Lab/texture.py
& $py -B Lab/export_restore.py natural vivid crisp
ffmpeg -i work/old_town_cross.y4m -vf "scale=1920:1080:flags=lanczos,format=yuv420p" -colorspace bt709 -color_trc bt709 -color_primaries bt709 -c:v libx264 -qp 24 -frames:v 12 work/street.mp4
& $py -B Lab/playtest.py street
& $py -B Lab/validation.py
~~~

The quality and validation scripts also expect the earlier comparison screenshots. Re-running them updates the tracked metrics and, for quality.py, the viewer crops.
