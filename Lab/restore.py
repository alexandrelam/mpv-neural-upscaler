# SPDX-License-Identifier: MIT
"""Train a contrast-normalized residual upscaler for mpv."""
import argparse
import torch
from torch import nn
from paths import root, work


def indices():
    idx = torch.arange(49).reshape(7, 7)
    for j in range(8):
        def transform(t):
            return torch.rot90(t if j < 4 else t.flip(1), j % 4, [0, 1]).flatten()
        z = transform(idx)
        z = z[z != 24]
        yield torch.cat([z - (z > 24).long(), 48 + transform(torch.arange(4).reshape(2, 2))])


def lanczos():
    d = torch.arange(-3, 4) + .25
    f = torch.sinc(d) * torch.sinc(d/3) * (d.abs() < 3)
    f = f / f.sum()
    k = torch.stack([torch.outer(a, b).flatten() for a in (f, f.flip(0)) for b in (f, f.flip(0))])
    return torch.cat([k[:, :24], k[:, 25:]], dim=1)


class Restore(nn.Module):
    def __init__(self, width=48, depth=2):
        super().__init__()
        self.skip = nn.Linear(48, 4, bias=False)
        self.skip.weight.data.copy_(lanczos())
        sizes = [48] + [width] * (depth-1) + [width//2] + [4]
        self.layers = nn.ModuleList(nn.Linear(a, b, bias=b != 4) for a, b in zip(sizes, sizes[1:]))

    def residual(self, x):
        for layer in self.layers[:-1]:
            x = torch.relu(layer(x))
        return self.layers[-1](x)

    def forward(self, x):
        scale = (.04 + x.square().mean(dim=1, keepdim=True)).sqrt()
        return self.skip(x) + scale * (self.residual(x / scale) - self.residual(x.new_zeros(1, 48)))


def load_model(path=root / 'restore.pt'):
    state = torch.load(path, weights_only=True, map_location='cpu')
    model = Restore(state['layers.0.weight'].size(0), sum(k.endswith('.bias') for k in state))
    model.load_state_dict(state)
    return model.eval()


def train(args):
    torch.manual_seed(47)
    torch.set_num_threads(4)
    data = torch.load(work / 'pairs.pt', weights_only=True)
    net = Restore(args.width, args.depth)
    opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.0001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=.00004)
    orders = list(indices())
    for step in range(args.steps):
        batch = data.index_select(0, torch.randint(len(data), (2048,))).index_select(1, orders[step % 8])
        if (step // 8) % 2:
            batch = -batch
        x, y = batch[:, :48], batch[:, 48:]
        delta = net(x) - y
        loss = (delta.square() + .0004).sqrt().mean() + .4 * delta.square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if (step+1) % 1000 == 0 or step+1 == args.steps:
            torch.save(net.state_dict(), work / (args.name + '.pt'))
            print(step+1, float(loss.detach()), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--width', type=int, default=48)
    p.add_argument('--depth', type=int, default=2)
    p.add_argument('--steps', type=int, default=16000)
    p.add_argument('--name', default='restore')
    train(p.parse_args())
