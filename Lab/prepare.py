# SPDX-License-Identifier: MIT
"""Construct a fixed 4K reference and a compressed 1080p YUV source for each test."""
from pathlib import Path
import subprocess as sp
from PIL import Image
from paths import work
frames=['A003C014_12050700000','A007C008_12050800000','A011C012_12050900000','A012C010_12050900000','A014C005_12051000000']
def ff(*args):
    sp.run(['ffmpeg','-hide_banner','-loglevel','error','-y',*args],cwd=work,check=True)
if __name__=='__main__':
    for i,name in enumerate(frames):
        im=Image.open(work/(name+'.jpg')).convert('RGB')
        assert im.size==(4096,2160)
        im.crop((128,0,3968,2160)).save(work/f'ref{i}.png',compress_level=1)
        ff('-i',f'ref{i}.png','-vf','scale=1920:1080:flags=lanczos:out_color_matrix=bt709:out_range=tv,format=yuv420p',
           '-colorspace','bt709','-color_trc','bt709','-color_primaries','bt709','-c:v','libx264','-qp','26','-frames:v','1',f'frame{i}.mp4')
        ff('-i',f'frame{i}.mp4','-vf','scale=in_color_matrix=bt709:in_range=tv:out_range=pc:flags=bicubic+full_chroma_int,format=rgb24',f'lr{i}.png')
