# SPDX-License-Identifier: MIT
"""Same coordinates for every method, on the last frame of each film pan."""
import subprocess as sp
import numpy as np
from PIL import Image
from paths import root, work
from temporal_test import pan_frame, MODES


def save():
    folder=root.parent/'crops'
    pipe=sp.check_output(['ffmpeg','-v','error','-i',str(work/'pan.mp4'),'-vf',
        'scale=in_color_matrix=bt709:in_range=tv:out_range=pc:flags=bicubic+full_chroma_int,format=rgb24',
        '-f','rawvideo','-'])
    decoded=np.frombuffer(pipe,np.uint8).reshape(12,1080,1920,3)
    for j,(cx,cy) in enumerate([(3060,710),(1510,925),(2790,535)]):
        i=4*j+3
        box=(cx+9-480,cy-300,cx+9+480,cy+300)
        images={'lr':Image.fromarray(decoded[i]).resize((3840,2160),Image.Resampling.NEAREST).crop(box),
                'ref':Image.fromarray(pan_frame(i)).crop(box)}
        for m in MODES:
            images[m]=Image.open(work/f'pan-{m}-seq-{i}.png').convert('RGB').crop(box)
        # Neutral gray shows no change. Bright/dark shows the signed history contribution.
        delta=np.asarray(images['temporal'],np.int16)-np.asarray(images['control'],np.int16)
        images['difference']=Image.fromarray((128+delta*16).clip(0,255).astype('uint8'))
        for m,im in images.items():
            im.save(folder/f'pan-{m}-{j}.png')


if __name__=='__main__':
    save()
