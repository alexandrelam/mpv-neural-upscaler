# Recurrent 1×

Use **Recurrent 1x.cmd** or press **Ctrl+G** in either existing launcher. **Ctrl+G** compares the two restoration models. **Ctrl+U** bypasses the selected model. **Ctrl+I** shows the rendering cost and drops. For heavily compressed H.264 movies, **Restore 1× remains the better first choice**. Both models softened texture. The recurrent version gained very little from earlier frames and scored worse on the 10-bit HEVC sample.

[Interactive comparison](../Restore.html) · [Same-frame comparison sheet](../Recurrent.png) · [Per-frame data](recurrent_quality.json)

## What changed

The experiment takes ideas from [ReBotNet](https://openaccess.thecvf.com/content/WACV2025/papers/Valanarasu_ReBotNet_Fast_Real-Time_Video_Enhancement_WACV_2025_paper.pdf) and [blind degradation-guided enhancement](https://arxiv.org/abs/2511.16137). It uses locally trained weights and our own architecture. It does not reproduce those papers' networks or use their checkpoints.

- A 12-pixel grid, two-stage block matching and subpixel refinement align the previous decoded and enhanced luma with the current picture. This uses the motion estimator from Temporal 2×. The search extends to five pixels per direction plus half a pixel of refinement. Large movement, disocclusion and fine edges can cause ghosting.
- The network takes the current luma, the aligned change in decoded luma, and the previous aligned neural correction. History fades when the decoded difference grows from about 3 to 16 luma codes. The restored frame feeds the next prediction. An extra saved pair protects paused redraws. The history buffer takes about 32 MiB at 1080p.
- A second output estimates local compression error from the pixels alone. Training uses the 9×9 root mean square luma error capped at eight limited-range codes. The estimate scales the predicted correction between 0.25× and 1.75×. The player bounds the final correction to ±15.2 codes and preserves constant regions by subtracting the flat response. Chroma and resolution are unchanged.
- A 16×12 sample grid estimates cuts. Changes in size, backward jumps and time gaps over 75 ms clear history. Small local cuts can escape the test. The cut and seek checks compare reset frames to a matched history-disabled model. The first frame of each of three synthetic pans and both forward and backward seek targets matched within 0.05 RGB codes.

The model has 12,184 parameters and 31 shader passes. Training used 37,800 sequences of four 48×48 patches from 18 training segments at three compression settings each. The 7,000-step version reached 86.25 VMAF on the motion sample. A second run started again from the Restore weights. It used a lower learning rate on existing features, an independent still and three consecutive pictures per batch item, plus a penalty on frame-to-frame error changes. This 4,000-step version reached 86.41 and is the version bundled here. We chose the model using these samples, so they are development results.

## How much did it recover?

| Sample | Frames | Input PSNR | Restore 1× | Recurrent 1× | Recurrent gain over input |
|---|---:|---:|---:|---:|---:|
| Film, AVC 0.764 Mbps | 18 | 39.615 | 39.800 | 39.728 | +0.114 dB |
| Film, AVC 1.414 Mbps | 18 | 41.932 | 42.081 | 41.961 | +0.029 dB |
| Film, HEVC Main 10 1.551 Mbps | 13 | 44.703 | 44.306 | 43.707 | −0.996 dB |
| Park Joy, AVC 1.473 Mbps | 12 | 22.576 | 22.591 | 22.592 | +0.016 dB |

These are the [same test sources, scoring and native mpv captures](Restore1x.md) with five prior frame steps for Recurrent. Park Joy is independent of training. The film used separate shots from the same movie. Its reference was already compressed. Dithering and color conversion affect small changes.

### Isolating motion history and local strength

[48 consecutive frames](recurrent_motion.json) from the newspaper shot at 0.764 Mbps, starting at 24 seconds. All recurrent variants stepped through the same video starting with an empty history. The three feature tests use the same trained weights. Disabling features without retraining measures their immediate effect in this network.

| Mode | PSNR Y ↑ | VMAF ↑ | Frame-change error ↓ |
|---|---:|---:|---:|
| Untreated | 39.1527 | 85.596 | 1.9270 |
| Restore 1× | 39.3422 | 86.503 | 1.8902 |
| Recurrent 1× | 39.3226 | 86.413 | 1.8868 |
| No history | 39.3211 | 86.417 | 1.8866 |
| Previous decoded frame only | 39.3229 | 86.418 | 1.8861 |
| Strength fixed at 1× | 39.3205 | 86.444 | 1.8957 |

History changed brightness by only 0.024 codes on average compared with the no-history run. Feedback alone added no measurable detail advantage here. Adaptive strength reduced frame-change error slightly at the cost of 0.03 VMAF. The frame-change metric compares consecutive brightness differences with the reference and includes errors in moving objects. It cannot establish a visible reduction in flicker. This short clip provides little evidence of a benefit from recurrence.

### Does the damage estimate work?

The [calibration check](recurrent_damage.json) compares predictions with the actual local error in raw luma for the 18 matched film frames at each bitrate. This CPU check starts with empty history and averages the 9×9 error estimates over 32×32 interior blocks. The correlation was 0.926 at 0.764 Mbps and 0.915 at 1.414 Mbps. Localizing higher-error regions worked better than judging overall severity. At the higher bitrate, the model predicted 2.06 codes of damage on average versus 1.40 measured. At the lower bitrate it predicted 2.02 versus 1.76. The model overestimated damage and failed to rank the two bitrates by average severity. That helps explain why adaptive strength alone is insufficient.

## Real-time playback

The hidden Windows mpv window used Vulkan, software decoding, a silent audio clock and null audio output. These four runs used immediate Vulkan presentation. GPU time is the sum of the final rolling pass averages, excluding decoding and display presentation. The recurrent shader ran at native size for the UHD test followed by ordinary Lanczos scaling.

| RX 6700 XT | Output | Frames | GPU time | Drops |
|---|---|---:|---:|---:|
| [AVC 1.41 Mbps, 24 fps](timing/recurrent-1920-film1400.json) | 1080p | 1,080 | 8.47 ms | 0 |
| [AVC Park Joy, 23.976 fps](timing/recurrent-1920-park-loop.json) | 1080p | 720 | 8.71 ms | 0 |
| [HEVC 10-bit, 24 fps](timing/recurrent-1920-hevc1400.json) | 1080p | 720 | 8.65 ms | 0 |
| [AVC 0.76 Mbps, 24 fps](timing/recurrent-3840-film750.json) | UHD | 1,080 | 9.40 ms | 0 |

Automatic Vulkan presentation performed poorly in the hidden window during this session. Over eight seconds it dropped [138 frames with no shader](timing/recurrent-auto-off.json) and [131 with Recurrent](timing/recurrent-auto-on.json). The cause outside the rendering passes was not isolated. Only **Recurrent 1x.cmd** selects immediate presentation. It can cause tearing. **Restore 1x.cmd** plus **Ctrl+G** retains mpv's automatic setting.

The [launcher check](timing/recurrent-final-launch.json) used a copy with a hidden parent, null audio and a space-containing filename. The [shortcut check](timing/recurrent-keys.json) confirmed the sequence of model changes and bypass. No physical display pacing, real audio device or feature-length film was tested.

## Reproduce

Use the [Restore 1× prerequisites](Restore1x.md), including the original matched captures and burst. Prepare pan.mp4 as in [Temporal](Temporal.md). Set MPV_SR_WORK to the scratch directory. From the project root run the following.

```powershell
python Lab/export_recurrent.py
python Lab/recurrent_test.py verify
python Lab/recurrent_test.py shots
python Lab/recurrent_test.py burst
python Lab/recurrent_quality.py samples burst
python Lab/recurrent_damage.py
python Lab/recurrent_crops.py
python Lab/recurrent_test.py keys --immediate
python Lab/recurrent_test.py speed --immediate
python Lab/recurrent_test.py present
python -m unittest discover -s Lab
```

To retrain, use the same restore-train.mkv and clean-film.pt as Restore 1×. Run `python Lab/recurrent_data.py` then `python Lab/recurrent.py --conservative`. Copy conservative.pt from the scratch folder to Lab/recurrent.pt to replace the bundled weights and rerun the exporter. Without the option, training produces the initial experimental model in the scratch folder.
