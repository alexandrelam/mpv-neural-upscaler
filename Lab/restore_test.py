# SPDX-License-Identifier: MIT
"""Use real mpv window output for Restore 1x quality and speed checks."""
import json
import sys
from paths import root, work

film = [1, 4, 6, 12, 14, 17, 19, 21, 22, 24, 25, 27, 29, 33, 37, 39, 42, 44]
park = [i*1001/24000 for i in range(5,120,10)]
sources = {'film':'film-ref.mkv','park':'motion.y4m','film750':'film750.mp4',
           'film1400':'film1400.mp4','hevc1400':'hevc1400.mp4','park1400':'park1400.mp4'}
player = root.parent/'Player'
shader = ['--glsl-shader='+str(player/'restore1x.glsl')]
controls = ['--script='+str(player/'cinema.lua')]


def captures(clips, burst=False):
    from playtest import resize,test
    resize(1920,1080)
    for clip in clips or sources:
        if clip in ('park','film'):
            modes = {'ref':[]}
        else:
            modes = {'input':[], 'restore':shader+controls, 'deblock':['--vf=lavfi=[deblock=filter=weak:block=8]']}
        targets = park if clip.startswith('park') else film[:13] if clip.startswith('hevc') else film
        if clip=='park':
            targets = [i/50 for i in range(5,120,10)]
        for mode,opts in modes.items():
            if '--restore-only' in sys.argv and mode!='restore':
                continue
            tag = f'r1-{clip}-{mode}'
            if burst:
                tag = f'burst-{clip}-{mode}'
                targets = [24+i/24 for i in range(48)]
            test(mode,sources[clip],tag,len(targets),opts,targets)
            samples = json.loads((work/(tag+'.json')).read_text())['stats']
            shots = [s for s in samples if 'capture' in s]
            assert len(shots)==len(targets)
            for i,(s,t) in enumerate(zip(shots,targets)):
                assert s['capture']==i+1 and abs(s['pts']-t)<.003, (s,t)
                assert s['active']==(mode=='restore') and (s['osd-width'],s['osd-height'])==(1920,1080)


def playback():
    from playtest import resize,test
    for width,title in [(1920,'film1400'),(1920,'park-loop'),(1920,'hevc1400'),(3840,'film750')]:
        resize(width,width*9//16)
        tag = f'restore-{width}-{title}'
        test('restore1x',title+'.mp4',tag,False,shader+controls)
        samples = json.loads((work/(tag+'.json')).read_text())['stats']
        assert all(s['active'] and s['osd-width']==width and s['shader']=='restore1x.glsl' for s in samples)


if __name__=='__main__':
    if sys.argv[1]=='shots':
        captures([s for s in sys.argv[2:] if not s.startswith('--')])
    elif sys.argv[1]=='burst':
        captures(['film','film750'],True)
    elif sys.argv[1]=='speed':
        playback()
    elif sys.argv[1]=='repeat':
        from playtest import resize,test
        resize(1920,1080)
        test('restore1x','film1400.mp4','restore-repeat',False,shader+controls)
    elif sys.argv[1]=='keys':
        from playtest import test
        test('vivid','film1400.mp4','restore-keys',False,['--end=14']+controls)
