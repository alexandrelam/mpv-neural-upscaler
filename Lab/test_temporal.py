# SPDX-License-Identifier: MIT
"""Reproduce the two-frame shader, check flat fields and verify the ablation."""
import unittest
import json
import torch
from paths import root
from export_temporal import load,shader


class TestTemporal(unittest.TestCase):
    @torch.no_grad()
    def test_shader(self):
        net=load(root/'temporal.pt')
        on,off=shader(net),shader(net,False)
        self.assertEqual(on,(root.parent/'Player'/'temporal.glsl').read_text())
        self.assertEqual(on.count('//!HOOK LUMA'),5)
        changes=[(a,b) for a,b in zip(on.splitlines(),off.splitlines()) if a!=b]
        self.assertEqual(len(changes),1)
        self.assertIn('float trust=0.0;',changes[0][1])
        self.assertIn('DECISION_tex',changes[0][0])
        x=torch.zeros(8,25)
        self.assertTrue(torch.allclose(net(x,x,torch.zeros(8,2)),torch.zeros(8,4),atol=1e-6))

    @torch.no_grad()
    def test_folded_bias(self):
        net=load(root/'temporal.pt')
        torch.manual_seed(55)
        cur=torch.randn(128,25)*.12
        cur[:,12]=0
        delta=torch.randn_like(cur)*.019
        shift=torch.rand(128,2)-.5
        unit=219/255/16
        x=torch.cat([cur[:,:12],cur[:,13:]],1)
        sigma=(.04*unit**2+x.square().mean(1,keepdim=True)).sqrt()
        h=torch.cat([x,delta,shift*sigma,delta.abs().mean(1,keepdim=True)],1)
        for layer in net.layers[:-1]:
            h=torch.relu(h@layer.weight.T+sigma*layer.bias)
        packed=net.skip(x)+net.layers[-1](h)-sigma*net.residual(torch.zeros(52))
        torch.testing.assert_close(packed,net(cur/unit,(cur+delta)/unit,shift)*unit,atol=1e-6,rtol=1e-5)

    def test_measured_history(self):
        data=json.loads((root/'temporal_quality.json').read_text())
        for name,clip in data.items():
            self.assertEqual(len(clip['frames']),12)
            for i,row in enumerate(clip['frames']):
                if i==0 or (name=='pan' and i%4==0):
                    self.assertLess(row['history_mae'],.01)
                else:
                    self.assertGreater(row['history_mae'],.01)


if __name__=='__main__':
    unittest.main()
