# SPDX-License-Identifier: MIT
"""CPU checks for trained weights, normalization folding and bundled shader parity."""
import unittest
import torch
from paths import root
from restore import indices, load_model
from export_restore import shader


class TestRestore(unittest.TestCase):
    def test_orders(self):
        for order in indices():
            self.assertEqual(order.sort().values.tolist(), list(range(52)))

    @torch.no_grad()
    def test_networks(self):
        torch.manual_seed(5)
        for name in ('natural', 'vivid'):
            net = load_model(root / (name+'.pt'))
            self.assertEqual(sum(p.numel() for p in net.parameters()), 9696)
            torch.testing.assert_close(net(torch.zeros(5,48)), torch.zeros(5,4))
            x = torch.randn(256,48)*.15
            unit = 219/255/16
            sigma = ((.04*unit**2) + x.square().mean(dim=1,keepdim=True)).sqrt()
            h = x
            for layer in net.layers[:-1]:
                h = torch.relu(h @ layer.weight.T + sigma*layer.bias)
            actual = net.skip(x) + net.layers[-1](h) - sigma*net.residual(torch.zeros(48))
            torch.testing.assert_close(actual, net(x/unit)*unit, atol=1e-6, rtol=1e-5)
            for mode in (['vivid', 'crisp'] if name=='vivid' else ['natural']):
                source = (root.parent / 'Player' / (mode+'.glsl')).read_text()
                self.assertEqual(source, shader(net, mode.title()))


if __name__ == '__main__':
    unittest.main()
