# SPDX-License-Identifier: MIT
import unittest
import numpy as np
import torch
from paths import root
from restore1x import load, compress
from export_restore1x import shader


class NativeRestoration(unittest.TestCase):
    def test_video_range(self):
        codes = np.array([16,45,128,235],dtype=np.uint8)
        patch = np.broadcast_to(codes[:,None,None], (4,64,64))
        for hevc in [False,True]:
            actual = compress(patch,26,hevc).mean((1,2))
            np.testing.assert_allclose(actual,codes,atol=2)

    @torch.no_grad()
    def test_export(self):
        net = load()
        src = shader(net)
        self.assertEqual(src,(root.parent/'Player'/'restore1x.glsl').read_text())
        self.assertEqual(src.count('//!HOOK LUMA'),23)
        self.assertNotIn('OUTPUT.w',src)
        flat = torch.tensor([-7.,0.,6.]).view(3,1,1,1).expand(3,4,20,20)
        y = net(flat)[:,:,6:-6,6:-6]
        torch.testing.assert_close(y,y[1:2].expand_as(y),atol=.0001,rtol=0.)
        self.assertLess(y.abs().max().item(),.06)


if __name__=='__main__':
    unittest.main()
