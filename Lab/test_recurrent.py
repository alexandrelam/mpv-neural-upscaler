# SPDX-License-Identifier: MIT
import unittest
import torch
from paths import root
from recurrent import load
from export_recurrent import shader


class RecurrentChecks(unittest.TestCase):
    @torch.no_grad()
    def test_graph(self):
        model=load()
        text=shader(model)
        self.assertEqual(text,(root.parent/'Player'/'recurrent.glsl').read_text())
        self.assertEqual(text.count('//!HOOK LUMA'),31)
        self.assertEqual(text.count('//!WHEN LUMA.w 1921 < LUMA.h 1081 < *'),31)
        self.assertNotIn('OUTPUT.w',text)
        for mode in ('memoryless','paironly','fixed'):
            self.assertNotEqual(text,shader(model,mode))
        self.assertEqual(sum(p.numel() for p in model.parameters()),12184)

    @torch.no_grad()
    def test_feedback_and_rejection(self):
        torch.manual_seed(124)
        model=load()
        x=torch.randn(1,1,48,48)*.2
        axis=(torch.arange(48)+.5)/24-1
        grid=torch.stack(torch.meshgrid(axis,axis,indexing='xy'),-1).unsqueeze(0)
        first,damage=model(x,None,None)
        self.assertTrue(((damage>=0)&(damage<=1)).all())
        self.assertGreater(float(damage.std()),.001)
        bad=torch.cat((x+3,first),1)
        torch.testing.assert_close(first,model(x,bad,grid)[0])
        one=model(x,torch.cat((x,first),1),grid)[0]
        two=model(x,torch.cat((x,one),1),grid)[0]
        self.assertGreater(float((one-first).abs().mean()),.00001)
        self.assertGreater(float((two-one).abs().mean()),.000001)
        self.assertLess(float((two-x).abs().max()),.951)


if __name__=='__main__':
    unittest.main()
