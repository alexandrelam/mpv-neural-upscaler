# SPDX-License-Identifier: MIT
"""Texture strength and error in consecutive frame changes, from mpv screenshots."""
import json
import numpy as np
from PIL import Image
from paths import root, work

MODES = ['lanczos', 'movie', 'natural', 'vivid', 'crisp']


def luma(filename):
    with Image.open(work / filename) as im:
        assert im.size == (3840, 2160)
        return np.asarray(im.convert('RGB'), np.float32) @ np.array([.2126, .7152, .0722], np.float32)


def gradient(y):
    # RMS adjacent-pixel difference. Includes noise and oversharpening.
    return float(np.sqrt(sum(np.mean(np.diff(y, axis=a)**2, dtype=np.float64) for a in (0,1))/2))


def average(rows):
    return {k:float(np.mean([r[k] for r in rows if k in r])) for k in rows[-1]}


def sequence(mode):
    rows = []
    prev = None
    tag = 'street-'+mode+'-seq'
    samples = json.loads((work / (tag+'.json')).read_text())['stats']
    assert set(round(s['pts']*50) for s in samples) == set(range(12))
    assert all(s['active'] == (mode!='lanczos') and s['hwdec-current']=='no' for s in samples)
    with (work / 'old_town_cross.y4m').open('rb') as f:
        assert f.readline().startswith(b'YUV4MPEG2 W3840 H2160 F50:1')
        for i in range(12):
            assert f.readline().startswith(b'FRAME')
            y = np.frombuffer(f.read(3840*2160), np.uint8).reshape(2160,3840)
            f.seek(3840*1080, 1)
            ref = np.clip((y.astype(np.float32)-16)*(255/219), 0, 255)
            pred = luma(f'{tag}-{i}.png')
            error = pred - ref
            row = dict(psnr_y=float(10*np.log10(255**2/np.mean(error**2))),
                       gradient=gradient(pred), reference_gradient=gradient(ref))
            if prev is not None:
                row['change_rmse'] = float(np.sqrt(np.mean((error-prev)**2)))
            rows.append(row)
            prev = error
    return dict(mean=average(rows), frames=rows)


if __name__ == '__main__':
    film = {m:[gradient(luma(f'{m}{i}.png')) for i in range(5)] for m in MODES+['ref']}
    print({m:float(np.mean(y)) for m,y in film.items()}, flush=True)
    street = {}
    for mode in MODES:
        street[mode] = sequence(mode)
        print(mode, street[mode]['mean'], flush=True)
    (root / 'validation.json').write_text(json.dumps(dict(film_gradient=film, street=street), indent=2))
