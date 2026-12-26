# Restore 1×

Drag a 1080p SDR movie onto **Restore 1x.cmd**. **Ctrl+U** bypasses the shader and **Ctrl+R** switches between restoration and the selected 2× model. **Ctrl+I** shows the active pass and dropped frames. [Interactive comparison](../Restore.html) · [2× pixel crops](../Restore.png)

The shader works on the decoded brightness plane at the native video resolution. A 1920×1080 frame leaves the filter at 1920×1080. A larger window uses ordinary mpv scaling afterwards. The launcher defaults to SDR, even dimensions up to 1920×1080 and 30.1 fps or less. Testing covered 23.976 and 24 fps. The filter leaves chroma alone. It uses no temporal history and cannot reconstruct grain or fine detail completely lost to compression.

## What changed in the picture

The largest improvement was on heavily compressed H.264. Look at the letters in Newsprint and the eyelid in Portrait. Smoothing the block edges also softens some texture. Compare with the pre-encode source to see how much texture is still missing.

| Test | Frames | Input PSNR | FFmpeg weak deblock | Restore | Change | Input → Restore SSIM |
|---|---:|---:|---:|---:|---:|---:|
| Film, AVC 0.764 Mbps | 18 | 39.615 | 39.478 | 39.800 | +0.185 dB | .96788 → .96948 |
| Film, AVC 1.414 Mbps | 18 | 41.932 | 41.671 | 42.081 | +0.150 dB | .97808 → .97901 |
| Film, HEVC Main 10 1.551 Mbps | 13 | 44.703 | 44.038 | 44.306 | −0.397 dB | .98280 → .98272 |
| Park Joy, AVC 1.473 Mbps | 12 | 22.576 | 22.575 | 22.591 | +0.015 dB | .62977 → .63184 |

The table averages [individual frame scores](restore1x_quality.json). PSNR and non-overlapping 8×8 SSIM use BT.709 luma from matched 8-bit RGB mpv window captures at 1920×1080, excluding the film's 140-pixel top and bottom padding. Dithering, clipping and color conversion affect small differences. The reference for the film is the already compressed 1920×800 VP8 release, before the additional encode. It has been padded to preserve the original framing. The separate Park Joy test used the first 120 full-frame uncompressed 1080p50 pictures retimed at 24000/1001. Video rates exclude audio. The comparison filter was FFmpeg's weak deblock with block size 8.

Restore increased PSNR on 18/18 and 17/18 H.264 film samples. The same film provided separate training and test shots, so those results may be optimistic. The gain on the independent foliage sequence was tiny. In the 10-bit HEVC test the nearly flat title frame lost 4.53 dB, accounting for most of the average regression. Use bypass for clean material. These small tests cannot establish a bitrate equivalence or general improvement across movies.

## Motion and playback

On [48 consecutive frames](restore1x_motion.json) starting 24 seconds into the 0.764 Mbps film test, VMAF rose from **85.60 to 86.50**. Weak deblocking scored 85.36. The mean absolute error of frame-to-frame brightness changes relative to the reference fell from 1.927 to 1.890 on a 0–255 scale. Weak deblocking scored 1.936. This simple measure includes motion and compression errors. It cannot isolate flicker. The two-second sample covers the newspaper shot. Each frame was requested by exact seek and checked against its timestamp. FFmpeg libvmaf used its default model on 1920×800 BT.709 4:2:0 conversions of the screenshots. These captures were separate from timed playback.

| RX 6700 XT playback | Window | Frames | GPU time | Drops |
|---|---|---:|---:|---:|
| [AVC 1.41 Mbps, 24 fps](timing/restore-1920-film1400.json) | 1080p | 1,080 | 6.52 ms | 2 |
| [Same test repeated](timing/restore-repeat.json) | 1080p | 1,080 | 6.56 ms | 0 |
| [Park Joy, AVC 23.976 fps](timing/restore-1920-park-loop.json) | 1080p | 720 | 6.47 ms | 0 |
| [HEVC 10-bit, 24 fps](timing/restore-1920-hevc1400.json) | 1080p | 720 | 6.49 ms | 0 |
| [AVC 0.76 Mbps, 24 fps](timing/restore-3840-film750.json) | UHD | 1,080 | 7.95 ms | 0 |

All timed runs had Restore active at every sample and zero decoder drops. The first run logged a null audio underrun near the two display drops around 8 seconds. The cause was not isolated. GPU time sums mpv's final rolling per-pass averages, including ordinary scaling in the UHD test. These measurements exclude decode and presentation. Playback used a hidden Vulkan window, software decoding, a silent audio track and null output. The Park Joy run repeats five seconds of footage six times. The tests do not establish monitor pacing or audio sync during an entire movie.

The [shortcut test](timing/restore-keys.json) exercised Restore, bypass, status, Temporal and both upscaling families. A [launcher smoke test](timing/restore-launch.json) redirected a copy of the batch launcher to the hidden UHD window with a path containing spaces.

## Training

The 10,452-parameter network packs 2×2 luma phases into four channels at half width and height. Six 3×3 convolutions with five 16-channel ReLU stages predict four corrections. The first convolution rejects uniform brightness shifts. The exporter subtracts the flat response and bounds corrections to ±0.06 normalized luma. It emits 23 GLSL passes including packing and unpacking. Weights are embedded in the shader. Playback needs no Python installation.

The initial gray-input encoding pipeline changed video levels. The corrected pipeline writes limited-range Y directly with neutral chroma. The unit test covers that failure. Training used 63,336 paired patches of motion-shifted wallpaper, synthetic edges and six frames each from Crowd Run, Ducks Take Off and In To Tree. After 14,000 updates this model scored −0.003 and −0.192 dB against the two H.264 film inputs. A further 10,000 updates used 86,400 additional pairs from a different excerpt of the same film with multiple H.264 and HEVC compression levels. Each tuning batch includes one initial patch and 23 film patches. The final model was selected after inspecting these benchmarks.

## Reproduction on Windows

Use the [lab environment](Results.md), FFmpeg with x264, x265 and libvmaf, and a recent Vulkan mpv. Run from the repository root. Set MPV_SR_WORK for scratch files or use the ignored work folder. Files needed in that folder are listed below.

- Use the [Xiph video-only test material](https://media.xiph.org/video/derf/) described in [Temporal](Temporal.md) for the three UHD training excerpts and [Park Joy](Results.md) for motion.y4m. Use the same Windows Theme wallpaper collection as the other lab models.
- From [Tears of Steel](https://media.xiph.org/tearsofsteel/tears_of_steel_1080p.webm) © Blender Foundation / mango.blender.org, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/), remux video only. Use FFmpeg input seeks of 00:01:00 and 00:04:00, with `-map 0:v:0 -an -c:v copy` and durations of 45 and 55 seconds respectively. Name the files restore-film.mkv and restore-train.mkv. The muxed excerpts include keyframe preroll. Test indices start at the first remuxed frame. Training and evaluation intervals do not overlap.

```powershell
python Lab/restore_clips.py
python Lab/restore_test.py shots
python Lab/restore_quality.py
python Lab/restore_crops.py
python Lab/restore_test.py burst
python Lab/restore_motion.py
python Lab/restore_test.py speed
python Lab/restore_test.py repeat
python Lab/restore_test.py keys
python -m unittest discover -s Lab
```

Optional retraining runs `python Lab/restore1x.py` followed by `python Lab/restore_tune.py`. These scripts reuse cached patch files. To deploy a new training run, copy clean-tuned.pt from the scratch folder to Lab/restore1x.pt and run `python Lab/export_restore1x.py`. This replaces the bundled weights and shader.
