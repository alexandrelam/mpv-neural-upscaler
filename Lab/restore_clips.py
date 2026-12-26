# SPDX-License-Identifier: MIT
"""Prepare controlled 1080p low bitrate clips with a silent playback clock."""
import subprocess as sp
from paths import work


def ff(opts):
    sp.run(['ffmpeg','-nostdin','-v','error','-y',*opts.split()],cwd=work,check=True)


def encode(title, source, vf, rate, frames, bitrate, hevc=False):
    common = (f'{source} -vf {vf} -frames:v {frames} -r {rate} -colorspace bt709 '
              f'-color_trc bt709 -color_primaries bt709 -b:v {bitrate}k -g 96 ')
    if hevc:
        common += '-c:v libx265 -pix_fmt yuv420p10le -preset fast -x265-params log-level=error:pools=5 '
    else:
        common += f'-c:v libx264 -preset medium -threads 6 -passlogfile {title} '
        ff(common+'-pass 1 -an -f null -')
        common += '-pass 2 '
    ff(common+f'-an {title}-v.mp4')
    ff(f'-i {title}-v.mp4 -f lavfi -i anullsrc=r=48000:cl=stereo -c:v copy -c:a aac -shortest {title}.mp4')
    sp.run(['ffprobe','-v','error','-select_streams','v','-show_entries',
            'stream=width,height,r_frame_rate,nb_frames,bit_rate',title+'.mp4'],cwd=work,check=True)


if __name__ == '__main__':
    # Frame indices are relative to the beginning of the remux including keyframe preroll.
    ff('-i restore-film.mkv -vf pad=1920:1080:0:140:black -frames:v 1080 -an '
       '-c:v ffv1 -level 3 -threads 5 -colorspace bt709 film-ref.mkv')
    for rate in [1400,750]:
        encode('film'+str(rate),'-i film-ref.mkv','null','24',1080,rate)
    encode('park1400','-r 24000/1001 -i motion.y4m','null','24000/1001',120,1400)
    ff('-stream_loop 5 -i park1400-v.mp4 -f lavfi -i anullsrc=r=48000:cl=stereo '
       '-c:v copy -c:a aac -shortest park-loop.mp4')
    encode('hevc1400','-i film-ref.mkv','null','24',720,1400,True)
