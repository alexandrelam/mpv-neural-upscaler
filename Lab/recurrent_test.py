# SPDX-License-Identifier: MIT
"""Use real frame steps so the shader accumulates state before comparisons."""
import json
import sys
from paths import root,work
from restore_test import film,park,player,controls,sources
from playtest import test,resize


def opts(mode):
    dest=player if mode in ('restore1x','recurrent') else work
    return ['--glsl-shader='+str(dest/(mode+'.glsl'))]+(controls if dest==player else [])


def check(tag,times):
    data=json.loads((work/(tag+'.json')).read_text())
    shots=[s for s in data['stats'] if 'capture' in s]
    assert len(shots)==len(times)
    for s,t in zip(shots,times):
        assert s['active'] and abs(s['pts']-t)<.003, (s,t)


def burst(modes):
    for mode in modes:
        tag='recseq-'+mode
        times=[24+i/24 for i in range(48)]
        test(mode,'film750.mp4',tag,48,opts(mode)+['--start=24'])
        check(tag,times)


def shots(clips):
    for clip in clips:
        times=park if clip.startswith('park') else film[:13] if clip.startswith('hevc') else film
        tag='r1-'+clip+'-recurrent'
        test('recurrent',sources[clip],tag,len(times),opts('recurrent'),times,preroll=5)
        check(tag,times)


def speed(presentation):
    for w,title in [(1920,'film1400'),(1920,'park-loop'),(1920,'hevc1400'),(3840,'film750')]:
        resize(w,w*9//16)
        tag=f'recurrent-{w}-{title}'
        test('recurrent',title+'.mp4',tag,False,opts('recurrent')+presentation)
        data=json.loads((work/(tag+'.json')).read_text())
        assert all(s['active'] and s['shader']=='recurrent.glsl' and s['osd-width']==w for s in data['stats'])
        assert any('update memory' in p['desc'] for p in data['passes'])


def verify():
    import numpy as np
    from PIL import Image
    def diff(a,i,b,k):
        def image(tag,j):
            return np.asarray(Image.open(work/f'{tag}-{j}.png'),dtype='f')
        return float(np.abs(image(a,i)-image(b,k)).mean())
    test('recurrent','pan.mp4','recurrent-seek',4,opts('recurrent'))
    check('recurrent-seek',[0,3/24,1/24,2/24])
    for m in ['memoryless','recurrent']:
        test(m,'pan.mp4','recseq-pan-'+m,12,opts(m))
        check('recseq-pan-'+m,[i/24 for i in range(12)])
    for i,k in enumerate([0,3,1]):
        assert diff('recurrent-seek',i,'recseq-pan-memoryless',k)<.05
    changes=[diff('recseq-pan-recurrent',i,'recseq-pan-memoryless',i) for i in range(12)]
    print('cut and motion MAE',changes)
    assert max(changes[::4])<.05 and min(changes[1::4])>.01


if __name__=='__main__':
    resize(1920,1080)
    action=sys.argv[1]
    presentation=['--vulkan-swap-mode=immediate'] if '--immediate' in sys.argv else []
    if action=='speed':
        speed(presentation)
    elif action=='present':
        for mode,args in [('off',[]),('on',opts('recurrent'))]:
            test(mode,'film1400.mp4','recurrent-auto-'+mode,False,['--end=8']+args)
    elif action=='burst':
        burst(sys.argv[2:] or ['recurrent','memoryless','paironly','fixed'])
    elif action=='shots':
        shots(sys.argv[2:] or ['film750','film1400','hevc1400','park1400'])
    elif action=='verify':
        verify()
    elif action=='keys':
        resize(3840,2160)
        test('restore1x','film750.mp4','recurrent-keys',False,['--end=14']+opts('restore1x')+presentation)
        samples=json.loads((work/'recurrent-keys.json').read_text())['stats']
        seen=[]
        for s in samples:
            if not seen or s.get('shader')!=seen[-1]:
                seen.append(s.get('shader'))
        assert seen==[s+'.glsl' if s else None for s in ('restore1x','recurrent',None,'recurrent',
                      'restore1x','vivid','recurrent','temporal','recurrent','crisp','recurrent','movie')],seen
