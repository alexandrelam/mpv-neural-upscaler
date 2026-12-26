# SPDX-License-Identifier: MIT
"""Use the same rectangles, video frames and rates as the Restore 1x viewer."""
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from paths import root
from restore_crops import scenes
from restore_quality import frame


def build():
    dest=root.parent/'crops'/'restore'
    for j,(i,x,y) in enumerate(scenes):
        area=(x-320,y-180,x+320,y+180)
        for rate in [750,1400]:
            img=frame('film'+str(rate),'recurrent',i).crop(area)
            img.save(dest/f'{j}-{rate}-recurrent.png')
            spatial=Image.open(dest/f'{j}-{rate}-restore.png')
            diff=(np.array(img,dtype='f')-np.array(spatial,dtype='f')) @ np.array([.2126,.7152,.0722])
            Image.fromarray(np.clip(128+diff*24,0,255).round().astype('uint8')).save(dest/f'{j}-{rate}-delta.png')
    sheet=Image.new('RGB',(1492,760),'#101416')
    draw=ImageDraw.Draw(sheet)
    font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',22)
    for col,(mode,title) in enumerate([('750-input','H.264   /   0.76 Mbps'),('750-restore','Restore 1×'),
                                       ('750-recurrent','Recurrent 1×'),('ref','Before re-encoding')]):
        x=14+col*370
        draw.text((x,12),title,font=font,fill='#99dfce' if col==2 else '#f0f3f6')
        for row,j in enumerate([0,1,5]):
            crop=Image.open(dest/f'{j}-{mode}.png').crop((231,125,409,235))
            sheet.paste(crop.resize((356,220),Image.Resampling.NEAREST),(x,54+row*230))
    draw.text((14,737),'Tears of Steel  © Blender Foundation / mango.blender.org  ·  CC BY 3.0  ·  2× pixel view',font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',13),fill='#bfc8cd')
    sheet.save(root.parent/'Recurrent.png')


if __name__=='__main__':
    build()
