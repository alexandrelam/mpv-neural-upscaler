# SPDX-License-Identifier: MIT
"""Make 7x7 decoded Y / four reference Y pairs for local CPU training."""
from pathlib import Path
import subprocess as sp
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import torch
from paths import work

N = 320


def pipe(args, data):
    return sp.run(['ffmpeg', '-v', 'error', *args.split(), 'pipe:1'],
                  input=data, stdout=sp.PIPE, check=True).stdout


def degrade(images, qp, kernel):
    raw = b''.join(im.tobytes() for im in images)
    enc = pipe(f'-f rawvideo -s {2*N}x{2*N} -pix_fmt rgb24 -i pipe:0 '
               f'-vf scale={N}:{N}:flags={kernel}:out_color_matrix=bt709:out_range=tv,format=yuv420p '
               f'-colorspace bt709 -g 1 -c:v libx264 -qp {qp} -f h264', raw)
    dec = pipe('-f h264 -i pipe:0 -vf extractplanes=y -f rawvideo', enc)
    return (np.frombuffer(dec, np.uint8).reshape(-1, N, N).astype(np.float32) - 16) / 219


def geometry(rng):
    # Slanted edges, wires and corners with a range of optical blur.
    im = Image.new('L', (4*N, 4*N), int(rng.integers(30, 226)))
    draw = ImageDraw.Draw(im)
    for _ in range(160):
        xy = rng.integers(-100, 4*N+100, 2)
        end = xy + rng.integers(-550, 550, 2)
        draw.line((*xy, *end), int(rng.integers(12, 244)), int(rng.integers(2, 80)))
    im = im.filter(ImageFilter.GaussianBlur(float(rng.uniform(.25, 2.8))))
    return im.resize((2*N, 2*N), Image.Resampling.LANCZOS).convert('RGB')


def generate():
    rng = np.random.default_rng(431)
    files = sorted(Path('C:/Windows/Web/Wallpaper').glob('Theme*/*.jpg'))
    assert len(files) == 16, 'Expected the original Windows Theme A-D wallpaper set'
    patches = []
    for path in files:
        im = Image.open(path).convert('RGB')
        for _ in range(15):
            x, y = rng.integers([0, 0], [im.width-2*N, im.height-2*N])
            patches.append(im.crop((x, y, x+2*N, y+2*N)))
    patches += [geometry(rng) for _ in range(48)]
    rng.shuffle(patches)
    samples = []
    for j in range(24):
        group = patches[j*12:j*12+12]
        qp = [17, 20, 23, 25, 26, 29][j % 6]
        kernel = 'bicubic' if j % 4 == 2 or j == 19 else 'lanczos'
        for im, low in zip(group, degrade(group, qp, kernel)):
            high = np.asarray(im, dtype=np.float32) @ np.array([.2126, .7152, .0722], np.float32) / 255
            target = high.reshape(N, 2, N, 2).transpose(0, 2, 1, 3).reshape(N, N, 4)
            windows = np.lib.stride_tricks.sliding_window_view(low, (7, 7))
            y, x = rng.integers(6, N-6, (2, 12000))
            a = windows[y-3, x-3].reshape(-1, 49)
            pair = np.concatenate([a[:, :24], a[:, 25:], target[y, x]], axis=1)
            samples.append(((pair - a[:, 24:25]) * 16).astype(np.float32))
        print(j+1, qp, kernel, flush=True)
    torch.save(torch.from_numpy(np.concatenate(samples)), work / 'pairs.pt')


if __name__ == '__main__':
    generate()
