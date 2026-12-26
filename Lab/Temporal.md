# Two-frame neural reconstruction on the RX 6700 XT

**Press Ctrl+T in the launcher** to switch between the current spatial mode and Temporal 2×. Vivid remains the default. Temporal ran in real time in three short playback tests. Adding the previous frame made a small difference on controlled pans and very little difference on the two natural video samples.

In the local [comparison viewer](../Compare.html), choose **Compare temporal reconstruction**. The first pair isolates the effect of history using the same weights. **Change ×16** displays the signed RGB difference amplified 16 times around neutral gray. It shows where the output changed, including errors. Select **4K reference** to judge whether those changes helped.

## What history contributed

The control shader runs the same network with the previous-frame differences, alignment and matching error set to zero. This isolates what the prior frame contributes. A comparison against Vivid also changes the network, training data and sharpening strength.

| Input | Frames scored | History off → on, PSNR Y (dB) | Gain | Detail correlation, off → on | Frame-change error, off → on |
|---|---:|---:|---:|---:|---:|
| Old Town Cross | 11 | 30.541 → 30.547 | +0.005 | 0.3496 → 0.3500 | 9.627 → 9.618 |
| Park Joy | 11 | 33.682 → 33.704 | +0.022 | 0.7425 → 0.7416 | 6.871 → 6.858 |
| Three controlled pans | 9 | 35.604 → 35.673 | +0.069 | 0.5376 → 0.5444 | 5.877 → 5.837 |

Gains use unrounded scores. Detail correlation is the normalized dot product of high-pass luma images from the output and reference. The filter subtracts the mean of four neighbors two pixels away. Higher means better alignment with reference detail. The second real clip actually lost a little correlation. Frame-change error is RMSE between consecutive output changes and reference changes at fixed coordinates. Lower is better. Motion and noise affect this measure, which cannot isolate shimmer.

| PSNR Y (dB) on identical frames | Vivid | Temporal 2× | Natural |
|---|---:|---:|---:|
| Old Town Cross | 30.251 | 30.547 | 30.689 |
| Park Joy | 32.784 | 33.704 | 34.160 |
| Three controlled pans | 35.054 | 35.673 | 35.830 |

Vivid produced stronger local contrast. Natural remained closest to the source by PSNR. A further 8,000 updates targeting unsharpened frames improved the temporal model’s absolute fidelity but left little extra benefit from history on real footage (+0.006 and +0.003 dB). This version remains a lab experiment. [Main results](temporal_quality.json) and [additional training results](temporal_fidelity.json) include per-frame measurements.

The first 12 UHD frames of each [SVT sequence](https://media.xiph.org/video/derf/) were downscaled with Lanczos, H.264 encoded at QP 24 and frame-stepped at the original 50 FPS timestamps. Three [Tears of Steel stills](../THIRD_PARTY.md) were each shifted right by three UHD pixels per frame for four frames with wraparound, downscaled with Lanczos and intra-coded at QP 22. These artificial pans give clean, known half-pixel offsets in the 1080p input. The first frame of each shot was excluded from the averages. Both cut frames and the three initial frames matched the no-history control exactly. All tests used mpv window captures. Video references use expanded video-range luma, while still references use BT.709 RGB-derived luma. These development samples are short, and the stills have synthetic motion. They do not establish perceptual superiority on full movies.

## Real-time playback

Same [Windows, Vulkan, hidden 3840×2160 window and null audio setup](Results.md) as the earlier runs. These are consecutive, paced frames from the retimed and repeated Park Joy excerpt. The launcher script and all five temporal shader passes were enabled. The last measurement sums the final rolling average of all six GPU passes, excluding decoding and presentation. It is not a worst-case frame time.

| 1080p source | Frames | Video / decoder drops | GPU average | Log |
|---|---:|---:|---:|---|
| H.264 · 23.976 FPS | 720 | 0 / 0 | 11.14 ms | [Log](timing/temporal-23976.json) |
| H.264 · 24 FPS | 720 | 0 / 0 | 15.59 ms | [Log](timing/temporal-24.json) |
| HEVC Main 10 SDR · 24 FPS | 1,200 | 0 / 0 | 14.72 ms | [Log](timing/temporal-hevc.json) |

An initial 8-pixel grid prototype dropped three frames in five seconds. The selected model uses a 12-pixel grid and additional video training. GPU load varied between runs. A separate [shortcut stress test](timing/temporal-keys.json) dropped one frame while switching modes. A [seek test](timing/temporal-seek.json) compared the first, forward-seek and backward-seek outputs with the control, then verified that normal stepping resumed temporal reconstruction. All four matched exactly. No physical display timing, real audio device or feature-length movie was tested.

## Implementation and limits

- The shader uses [libplacebo storage buffers](https://libplacebo.org/custom-shaders/#buffers) for about 16 MiB of luma history. It reads the previous rendered frame and keeps one additional copy for redraws. It never feeds its own enhanced output back into the model. There is no future-frame wait.
- A 16×12 sample grid estimates cuts and detects repeat renders. [mpv's PTS parameter](https://mpv.io/manual/master/#options-glsl-shader-opts) lets the shader reset on backward time or gaps above 75 ms. Size changes also reset history. The sampled check can miss a localized change.
- Block matching searches up to five input pixels horizontally and vertically. A local optical flow estimate refines the shift by up to half a pixel. A local error test reduces history use when correspondence looks unreliable. Faster motion, occlusions, grain and thin moving lines can still cause ghosting or block edges.
- Neural fusion takes two 5×5 patches, fractional displacement and matching error. A 52-input network with 48, 40 and 24 hidden units predicts four luma samples with a linear skip. A final pass places them in the 2×2 output. The 1080p allocation is guarded by shader size conditions.
- Training used 24,000 updates on generated shifts from Windows wallpaper crops, synthetic edges and the first UHD frames of Crowd Run, Ducks Take Off and In To Tree. A further 11,500 updates mixed those samples with real adjacent pairs from the first six frames of the three training clips at QP 19 and 25. The two evaluation clips were excluded. Training favors modest local contrast. The shipped model is the adapted checkpoint.

## Reproduce

Use the [Windows environment](Results.md), [training assets](Enhancement.md), existing street.mp4, original ref0.png through ref4.png and playback clips. In the scratch folder, supply the first 12 complete Y4M frames of park_joy_2160p50.y4m as park_joy-motion.y4m. Use the same naming convention for six complete frames of each of the three training clips if retraining. The scripts retain extracted media under MPV_SR_WORK or the ignored work directory.

~~~powershell
& $py -B Lab/export_temporal.py
& $py -B Lab/temporal_test.py prepare street park pan
& $py -B Lab/temporal_test.py seek keys speed
& $py -B Lab/temporal_quality.py
& $py -B Lab/temporal_crops.py
& $py -B Lab/test_temporal.py
~~~

To retrain, use the commands below. The local exporter writes experimental shaders to the scratch folder, preserving the player files. The no-history controls differ only in the trust multiplier.

~~~powershell
& $py -B Lab/temporal_train.py
& $py -B Lab/temporal_video.py
& $py -B Lab/export_temporal.py --local --fidelity
& $py -B Lab/temporal_test.py street park pan --fidelity
& $py -B Lab/temporal_quality.py --fidelity
~~~
