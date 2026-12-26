# SPDX-License-Identifier: MIT
"""Run mpv in an invisible native 3840x2160 parent, with a real Vulkan swap chain."""
import ctypes as c, os, subprocess as sp, sys, json, statistics, time
from pathlib import Path
out=Path(__file__).resolve().parent
from paths import work
u=c.windll.user32
u.SetProcessDPIAware()
u.CreateWindowExW.restype=c.c_void_p
def resize(width,height):
    if not u.SetWindowPos(hwnd,None,0,0,width,height,0x0016):
        raise RuntimeError('Could not resize benchmark window')
hwnd=u.CreateWindowExW(0,'STATIC','SR benchmark',0x80000000,0,0,3840,2160,None,None,None,None)
assert hwnd
def test(name,source,tag,shot=False,extra=(),targets=None,preroll=0):
    env=dict(os.environ,SR_TAG=str(work/tag))
    if targets is not None: env['SR_TARGETS']=json.dumps(targets)
    if preroll: env['SR_PREROLL']=str(preroll)
    opt=['--no-config','--load-scripts=no','--no-resume-playback','--no-save-position-on-quit','--no-osc',
         '--no-osd-bar','--osd-level=0','--no-border','--focus-on=never','--vo=gpu-next','--gpu-api=vulkan',
         '--hwdec=auto','--scale=lanczos','--cscale=ewa_lanczos','--dscale=mitchell',
         '--gpu-shader-cache-dir='+str(work/'cache'),'--wid='+str(hwnd),'--ao=null',
         '--script='+str(out/'measure.lua'),'--no-terminal','--log-file='+str(work/(tag+'.log'))]
    if name.startswith('fs') or name in ('movie','detail','natural','vivid','crisp'): opt+=['--glsl-shader='+str((out if name.startswith('fs') else out.parent/'Player')/(name+'.glsl'))]
    if name=='bicubic': opt+=['--scale=bicubic']
    if not tag.endswith('-movie'):
        opt+=['--hwdec=no','--cscale=bicubic_fast']
    if shot:
        env['SR_FRAMES']=str(int(shot))
        opt+=['--pause','--screenshot-high-bit-depth=no','--screenshot-format=png','--screenshot-png-compression=1']
        env['SR_CAPTURE']=str(work/(tag+'.png'))
    begin=time.perf_counter()
    p=sp.Popen(['mpv.exe',*opt,*extra,'--',str(work/source)],env=env,cwd=work,creationflags=sp.CREATE_NO_WINDOW)
    msg=c.create_string_buffer(128)
    while p.poll() is None:
        while u.PeekMessageW(msg,None,0,0,1):
            u.TranslateMessage(msg)
            u.DispatchMessageW(msg)
        if time.perf_counter()-begin>(15+int(shot) if shot else 65):
            p.kill()
            raise RuntimeError('timeout '+tag)
        time.sleep(.005)
    elapsed=time.perf_counter()-begin
    report=work/(tag+'.json')
    data=json.loads(report.read_text()) if report.exists() else {}
    samples=data.get('stats',[])
    print(tag,p.returncode,round(elapsed,3),len(samples),samples[-1:] or 'no samples',flush=True)
    if p.returncode or not samples: raise RuntimeError(tag)
    data['wall_seconds']=elapsed
    report.write_text(json.dumps(data,indent=2))
if __name__=='__main__':
    for name in sys.argv[1:]:
        if name in ('natural','vivid','crisp'):
            for source, suffix in [('movie','23976'),('movie24','24'),('movie10','hevc')]:
                test(name,source+'.mp4',name+'-'+suffix)
        elif name=='modern-keys':
            test('vivid','movie24.mp4',name,False,['--end=11','--script='+str(out.parent/'Player'/'cinema.lua')])
        elif name=='street':
            for mode in ('lanczos','movie','natural','vivid','crisp'):
                test(mode, 'street.mp4', 'street-'+mode+'-seq', 12)
        elif name=='restore-shots':
            for mode in ('natural','vivid','crisp'):
                for i in range(5): test(mode,f'frame{i}.mp4',mode+str(i),True)
        elif name=='shots':
            for i in range(5):
                for shader in ('lanczos','fs8','fs16','bicubic'):
                    test(shader,f'frame{i}.mp4',shader+str(i),True)
        elif name=='check': test('fs16','frame4.mp4','check',True)
        elif name=='newshots':
            for i in range(5): test('movie',f'frame{i}.mp4','movie'+str(i),True)
        elif name=='detailshots':
            for i in range(5): test('detail',f'frame{i}.mp4','detail'+str(i),True)
        elif name in ['hevc','controls']:
            test('movie','movie10.mp4' if name=='hevc' else 'motion.mp4',name,False,['--script='+str(out.parent/'Player'/'cinema.lua')])
        elif name in ['film','film24']:
            test('movie','movie.mp4' if name=='film' else 'movie24.mp4',name,False,['--script='+str(out.parent/'Player'/'cinema.lua')])
        elif name in ['cinema','cinema24']:
            test('fs8','movie.mp4' if name=='cinema' else 'movie24.mp4',name,False,['--script='+str(out.parent/'Player'/'cinema.lua')])
        else: test(name,'movie.mp4',name+'-movie')
