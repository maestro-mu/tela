#!/usr/bin/env python3
import array
import hashlib
import json
import math
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parent
REVIEW=ROOT/'review'
REVIEW.mkdir(exist_ok=True)
old=Path('/home/mune/tela/work/volta/pr1-final-sync/review/native-cli.mp4')
new=REVIEW/'native-cli.mp4'
records={}
for name,path in [('old_candidate',old),('new_candidate',new)]:
 probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-show_format','-of','json',str(path)],text=True))
 info={'file':str(path),'file_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
       'streams':[{k:s[k] for k in ['codec_type','codec_name','width','height','r_frame_rate','nb_frames','sample_rate','channels','duration'] if k in s} for s in probe['streams']]}
 command=['ffmpeg','-v','error','-i',str(path),'-map','0:v:0','-pix_fmt','rgb24','-f','rawvideo','-']
 process=subprocess.Popen(command,stdout=subprocess.PIPE)
 frame_bytes=640*1152*3;digest=hashlib.sha256();frames=[];nonblank=True
 while True:
  frame=process.stdout.read(frame_bytes)
  if not frame:break
  if len(frame)!=frame_bytes:raise RuntimeError('partial decoded frame')
  digest.update(frame);frames.append(hashlib.sha256(frame).hexdigest())
  nonblank &= min(frame)<max(frame)
 if process.wait()!=0:raise RuntimeError('video decode failed')
 info.update(rgb24_sha256=digest.hexdigest(),frame_count=len(frames),every_frame_nonblank=nonblank,
             moving=len(set(frames))>1,frame_sha256=frames)
 pcm=subprocess.check_output(['ffmpeg','-v','error','-i',str(path),'-map','0:a:0','-acodec','pcm_f32le','-f','f32le','-'])
 values=array.array('f');values.frombytes(pcm)
 info.update(pcm_f32le_sha256=hashlib.sha256(pcm).hexdigest(),pcm_floats=len(values),
             pcm_finite=all(math.isfinite(x) for x in values),pcm_peak=max(map(abs,values)),
             pcm_rms=math.sqrt(sum(x*x for x in values)/len(values)))
 records[name]=info
records['identities']={'old_candidate':'1c02110bad18a7e6bd49c61b697b4c7642a7779b','new_candidate':'6b3d9166bce353e1746ba210826c9a701accc5b6'}
records['comparison']={'mp4_container_bit_exact':records['old_candidate']['file_sha256']==records['new_candidate']['file_sha256'],'decoded_rgb24_bit_exact':records['old_candidate']['rgb24_sha256']==records['new_candidate']['rgb24_sha256'],
 'decoded_pcm_f32_bit_exact':records['old_candidate']['pcm_f32le_sha256']==records['new_candidate']['pcm_f32le_sha256']}
for name,path in [('old',old),('new',new)]:
 subprocess.run(['ffmpeg','-v','error','-y','-i',str(path),'-vf',r'select=eq(n\,0)+eq(n\,35)+eq(n\,70)+eq(n\,105)+eq(n\,140),scale=320:576,tile=5x1','-frames:v','1',str(REVIEW/(name+'-strip.png'))],check=True)
 subprocess.run(['ffmpeg','-v','error','-y','-i',str(path),'-vf',r'select=eq(n\,70),crop=320:320:160:400','-frames:v','1',str(REVIEW/(name+'-detail.png'))],check=True)
 subprocess.run(['ffmpeg','-v','error','-y','-i',str(path),'-vn','-acodec','pcm_f32le',str(REVIEW/(name+'-audio.wav'))],check=True)
subprocess.run(['ffmpeg','-v','error','-y','-i',str(old),'-i',str(new),'-filter_complex','[0:v][1:v]hstack=inputs=2[v]',
 '-map','[v]','-map','1:a:0','-c:v','libx264','-crf','18','-preset','fast','-c:a','copy','-pix_fmt','yuv420p','-movflags','+faststart',str(REVIEW/'old-new-side-by-side.mp4')],check=True)
records['artifacts']=[{'path':str(p),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(REVIEW.iterdir()) if p.is_file()]
(ROOT/'media-comparison.json').write_text(json.dumps(records,indent=2)+'\n')
assert records['comparison']['decoded_rgb24_bit_exact'] and records['comparison']['decoded_pcm_f32_bit_exact']
assert records['new_candidate']['frame_count']==141 and records['new_candidate']['pcm_finite'] and records['new_candidate']['every_frame_nonblank']
print(json.dumps(records['comparison']))
