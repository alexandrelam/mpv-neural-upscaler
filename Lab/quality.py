# SPDX-License-Identifier: MIT
"""Save lossless pixel crops and compare full-frame BT.709 luma to the same UHD reference."""
from pathlib import Path
import numpy as np, json
from PIL import Image,ImageDraw,ImageFont
out=Path(__file__).resolve().parent
from paths import work
assets=out.parent/'crops'
assets.mkdir(exist_ok=True)
methods=['lr','bicubic','lanczos','fs8','fs16','ef','movie','detail','natural','vivid','crisp','ref']
titles=['Before · 1080p input','Bicubic','Lanczos','FSRCNNX 8','FSRCNNX 16','EfRLFN','Movie 2x','Movie 2x Detail','Natural','After · Vivid','Crisp','4K reference']
points=[(2790,535),(2650,635),(1510,925),(1900,885),(3060,710)]
def luma(im):
    x=np.array(im,dtype=np.float32)
    return x[:,:,0]*.2126+x[:,:,1]*.7152+x[:,:,2]*.0722
def scores(ref,x):
    mse=np.mean((ref-x)**2,dtype=np.float64)
    def avg(a):
        return a.reshape(270,8,480,8).mean(axis=(1,3),dtype=np.float64)
    a,b=avg(ref),avg(x)
    ssim=((2*a*b+6.5025)*(2*(avg(x*ref)-a*b)+58.5225))/((a*a+b*b+6.5025)*(avg(x*x)+avg(ref*ref)-a*a-b*b+58.5225))
    return {'psnr_y':10*np.log10(255**2/mse),'ssim_y_8x8':ssim.mean(),'bias':float(np.mean(x-ref))}
rows=[]
for i,(cx,cy) in enumerate(points):
    ref=luma(Image.open(work/f'ref{i}.png'))
    row={}
    for m in methods:
        im=Image.open(work/f'{m}{i}.png').convert('RGB')
        if m=='lr':
            # Repeat decoded pixels before cropping so even odd crop origins align.
            assert im.size==(1920,1080)
            im=im.resize((3840,2160),Image.Resampling.NEAREST)
        assert im.size==(3840,2160)
        if m!='ref': row[m]=scores(ref,luma(im))
        im.crop((cx-480,cy-300,cx+480,cy+300)).save(assets/f'{m}-{i}.png',compress_level=3)
    print(i,[(m,round(q['psnr_y'],2),round(q['bias'],2)) for m,q in row.items()],flush=True)
    rows.append(row)
(out/'quality.json').write_text(json.dumps(rows,indent=2))
for m in methods[:-1]:
    print(m,[round(np.mean([r[m][k] for r in rows]),5) for k in rows[0][m]])
sheet=Image.new('RGB',(4*356+5*10,3*255+60),'#10151c')
draw=ImageDraw.Draw(sheet)
font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',21)
for col,m in enumerate(['lr','vivid','crisp','ref']):
    x=10+col*366
    draw.text((x+4,10),titles[methods.index(m)],font=font,fill='#8ae4c8' if col==1 else '#f0f3f6')
    for j,i in enumerate([2,4,0]):
        im=Image.open(assets/f'{m}-{i}.png')
        sheet.paste(im.crop((302,178,658,422)),(x,50+j*255))
sheet.save(out.parent/'Comparison.png')
