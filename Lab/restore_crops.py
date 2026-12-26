# SPDX-License-Identifier: MIT
"""Export matched film crops and an unamplified before/after sheet."""
from PIL import Image, ImageDraw, ImageFont
import numpy as np
from paths import root
from restore_quality import frame

scenes = [(9,570,475),(2,955,325),(4,655,375),(7,980,550),(13,850,560),(14,1050,325)]


def build():
    dest = root.parent/'crops'/'restore'
    dest.mkdir(exist_ok=True,parents=True)
    for j,(i,x,y) in enumerate(scenes):
        area = (x-320,y-180,x+320,y+180)
        frame('film','ref',i).crop(area).save(dest/f'{j}-ref.png')
        for rate in [750,1400]:
            crops = {}
            for mode in ['input','restore','deblock']:
                crops[mode] = frame('film'+str(rate),mode,i).crop(area)
                crops[mode].save(dest/f'{j}-{rate}-{mode}.png')
            diff = (np.array(crops['restore'],dtype='f')-np.array(crops['input'],dtype='f')) @ np.array([.2126,.7152,.0722])
            Image.fromarray(np.clip(128+diff*12,0,255).round().astype('uint8')).save(dest/f'{j}-{rate}-diff.png')
    sheet = Image.new('RGB',(1260,834),'#101416')
    canvas = ImageDraw.Draw(sheet)
    font = ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',24)
    for col,(mode,title) in enumerate([('750-input','Before  ·  0.76 Mbps'),('750-restore','After  ·  Restore 1×'),('ref','Before re-encoding')]):
        x = 18+col*412
        canvas.text((x,12),title,font=font,fill='#99dfce' if col==1 else '#f0f3f6')
        for row,j in enumerate([0,1,2]):
            crop = Image.open(dest/f'{j}-{mode}.png').crop((220,120,420,240))
            sheet.paste(crop.resize((400,240),Image.Resampling.NEAREST),(x,58+row*250))
    canvas.text((18,821),'Tears of Steel  © Blender Foundation / mango.blender.org  ·  CC BY 3.0  ·  2× pixel view',font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',13),fill='#bfc8cd',anchor='ls')
    sheet.save(root.parent/'Restore.png')


if __name__=='__main__':
    build()
