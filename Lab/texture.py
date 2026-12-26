# SPDX-License-Identifier: MIT
"""Fine-tune with real footage and a local frequency loss on 8x8 output blocks."""
import numpy as np
from PIL import Image
import torch
from paths import work
from pairs import degrade, N
from restore import load_model


def blocks():
    rng = np.random.default_rng(59)
    sources = []
    for name in ['crowd_run', 'ducks_take_off', 'in_to_tree']:
        with (work / (name+'.y4m')).open('rb') as f:
            assert f.readline().startswith(b'YUV4MPEG2 W3840 H2160')
            assert f.readline().startswith(b'FRAME')
            y = np.frombuffer(f.read(3840*2160), np.uint8).reshape(2160, 3840)
            sources.append(Image.fromarray(np.clip(np.rint((y.astype(float)-16)*255/219), 0, 255).astype('uint8')))
    data = []
    for j in range(12):
        group = []
        for i in range(12):
            im = sources[i % 3]
            x, y = rng.integers([0, 0], [im.width-2*N, im.height-2*N])
            group.append(im.crop((x, y, x+2*N, y+2*N)).convert('RGB'))
        for im, low in zip(group, degrade(group, [17,20,22,24,26,28][j%6],
                                           'bicubic' if j in [2,5,7] else 'lanczos')):
            high = np.asarray(im, np.float32)[:, :, 0] / 255
            y, x = rng.integers(6, N-10, (2, 3000))
            a = np.lib.stride_tricks.sliding_window_view(low, (10, 10))[y-3, x-3]
            b = np.lib.stride_tricks.sliding_window_view(high, (8, 8))[2*y, 2*x]
            data.append(np.concatenate([a.reshape(-1, 100), b.reshape(-1, 64)], axis=1))
    return torch.from_numpy(np.concatenate(data)) * 16


def dct():
    k = torch.arange(8)
    basis = torch.cos(torch.pi/8 * k[:, None] * (k+.5)) / 2
    basis[0] /= 2**.5
    return basis


def tune(resume=False):
    torch.manual_seed(64)
    torch.set_num_threads(4)
    data = blocks()
    net = load_model(work / ('natural.pt' if resume else 'deep.pt'))
    base = torch.load(work / 'pairs.pt', weights_only=True)
    basis = dct()
    grid = torch.arange(8)
    radius = (grid.square()[:, None] + grid.square()).sqrt()
    weights = ((radius - 2) / 2).clamp(0, 1) * ((7-radius)/1.5).clamp(0, 1)
    stages = [('natural', 8500, .00055), ('vivid', 7500, .00038)]
    if resume:
        # Match the random batches used when both stages run in one process.
        for _ in range(stages[0][1]):
            torch.randint(len(data), (96,))
            torch.randint(len(base), (512,))
    for name, steps, lr in stages[int(resume):]:
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=.0001)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.000025)
        for step in range(steps):
            batch = data.index_select(0, torch.randint(len(data), (96,)))
            def augment(t):
                if step % 2:
                    t = t.flip(1)
                return torch.rot90(t, (step//2) % 4, [1, 2]) * (-1 if step % 16 < 8 else 1)
            lo = augment(batch[:, :100].reshape(-1, 10, 10))
            hi = augment(batch[:, 100:].reshape(-1, 8, 8))
            patch = lo.unfold(1, 7, 1).unfold(2, 7, 1).reshape(-1, 49)
            center = patch[:, 24:25]
            x = torch.cat([patch[:, :24], patch[:, 25:]], dim=1) - center
            aux = base.index_select(0, torch.randint(len(base), (512,)))
            p = net(torch.cat([x, aux[:, :48]]))
            pred = (p[:-512] + center).reshape(-1, 4, 4, 2, 2).transpose(2, 3).reshape(-1, 8, 8)
            if name == 'vivid':
                # Encourage stronger mid-frequency edges with bounded overshoot.
                pool = torch.nn.functional.avg_pool2d
                blur = pool(hi, 3, 1, 1, count_include_pad=False)
                wide = pool(hi, 5, 1, 2, count_include_pad=False)
                band = .65 * (hi-blur) + .42 * (hi-wide)
                hi = hi + .85 * torch.tanh(band / .85)
            diff = pred - hi
            reg = p[-512:] - aux[:, 48:]
            loss = .3 * ((reg.square()+.0004).sqrt().mean() + .4 * reg.square().mean())
            loss = loss + (diff.square()+.0004).sqrt().mean() + .5 * diff.square().mean()
            if name == 'vivid':
                # Reward plausible high-frequency energy even when phase is ambiguous.
                def spectrum(t):
                    return ((basis @ t @ basis.T).square() + .0004).sqrt()
                target = spectrum(hi)
                loss = loss + 1.5 * ((spectrum(pred) - target).abs() * weights).mean()
                # Penalize excess two-pixel periodic error in smooth areas.
                cells = diff.reshape(-1,4,2,4,2).mean((1,3))
                loss = loss + .45 * (cells-cells.mean((1,2),keepdim=True)).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            if (step+1) % 1000 == 0 or step+1 == steps:
                print(name, step+1, float(loss.detach()), flush=True)
                torch.save(net.state_dict(), work / (name+'.pt'))


if __name__ == '__main__':
    tune()
