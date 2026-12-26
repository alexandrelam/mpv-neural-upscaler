# SPDX-License-Identifier: MIT
"""Generate controlled movie pans, capture native UHD output, and time playback."""
import subprocess as sp
import sys
import numpy as np
from PIL import Image
from paths import root,work
from playtest import test

PAN = [4,2,0]
MODES = ['temporal','control','vivid','natural']
CLIPS = {'street':'street.mp4','park':'park_joy-24.mp4','pan':'pan.mp4'}


def pan_frame(i):
    # Shift horizontally by 1.5 input pixels each frame, then hard cut.
    return np.roll(np.asarray(Image.open(work/f'ref{PAN[i//4]}.png')),3*(i%4),axis=1)


def prepare():
    from temporal_video import encode
    encode('park_joy',24,12)
    args = '-f rawvideo -s 3840x2160 -r 24 -pix_fmt rgb24 -i pipe:0 -vf scale=1920:1080:flags=lanczos:out_color_matrix=bt709:out_range=tv,format=yuv420p -colorspace bt709 -color_trc bt709 -color_primaries bt709 -c:v libx264 -qp 22 -g 1 pan.mp4'
    with sp.Popen(['ffmpeg','-v','error','-y',*args.split()],cwd=work,stdin=sp.PIPE) as p:
        for i in range(12):
            p.stdin.write(pan_frame(i).tobytes())
        p.stdin.close()
        if p.wait():
            raise RuntimeError('pan encode failed')


def options(mode,local):
    base = work if mode in ('control','single') or local else root.parent/'Player'
    return ['--glsl-shader='+str(base/(mode+'.glsl'))] if mode in ('temporal','control','fidelity','single') else []


if __name__=='__main__':
    args=sys.argv[1:]
    local='--local' in args
    if 'prepare' in args:
        prepare()
    if 'keys' in args:
        test('vivid','movie24.mp4','temporal-keys',False,['--end=11','--script='+str(root.parent/'Player'/'cinema.lua')])
    if 'seek' in args:
        test('temporal','pan.mp4','temporal-seek',4,options('temporal',local))
        for i,k in enumerate([0,3,1,2]):
            expected='control' if i<3 else 'temporal'
            got=np.asarray(Image.open(work/f'temporal-seek-{i}.png'),np.float32)
            ref=np.asarray(Image.open(work/f'pan-{expected}-seq-{k}.png'),np.float32)
            mae=float(np.abs(got-ref).mean())
            print('Frame',k,'vs',expected,'MAE',mae)
            assert mae<.05
    if '--fidelity' in args:
        MODES=['fidelity','single']
        local=True
    for clip,source in CLIPS.items():
        if clip in args:
            for mode in MODES:
                if '--spatial' in args and mode not in ('vivid','natural'): continue
                if '--fusion' in args and mode in ('vivid','natural'): continue
                test(mode,source,clip+'-'+mode+'-seq',12,options(mode,local))
    if 'speed' in args:
        for source,label in [('movie','23976'),('movie24','24'),('movie10','hevc')]:
            test('temporal',source+'.mp4','temporal-'+label,False,options('temporal',local)+
                 ['--script='+str(root.parent/'Player'/'cinema.lua')])
