import argparse,json,random,math,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
import tifffile
from PIL import Image,ImageDraw
p=argparse.ArgumentParser();p.add_argument('--run',required=True,type=Path);p.add_argument('--annotation',required=True,type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--count',type=int,default=300);p.add_argument('--seed',type=int,default=42);p.add_argument('--min-side',type=int,default=24);p.add_argument('--max-side',type=int,default=1024);p.add_argument('--exclude-reviews',nargs='*',type=Path,default=[]);p.add_argument('--source',choices=['outside','inside','all'],default='outside');a=p.parse_args()
root=Path.cwd(); ann=json.loads(a.annotation.read_text()); assert len(ann['images'])==1
img=ann['images'][0]; name=img['name']; W,H=img['size']; region=json.loads(Path('data/negative_review/spatial_regions.json').read_text())[name]; assert region['size']==[W,H] and region['path']==img['path'] and region['axis']=='x'
def crop_bounds(b):
 x,y,w,h=b; pad=int(max(w,h)*.25);return max(0,int(x-pad)),max(0,int(y-pad)),min(W,int(x+w+pad)),min(H,int(y+h+pad))
def partition(b):
 x0,_,x1,_=crop_bounds(b)
 return next((k for k,(lo,hi) in region['regions'].items() if lo<=x0 and x1<=hi),None)
labels={f"{name}_{b['id']}_present":b for b in img['boxes']}; checked=0
for line in Path('data/manifests/em_domain_v2_mixed.jsonl').open():
 r=json.loads(line)
 if r['id'] in labels:
  assert partition(labels[r['id']]['bbox'])==r['partition'],r['id'];checked+=1
assert checked>0,'No matching manifest records'
print('Verified partitions:',checked)
# Spatial index: reject near-duplicates of all annotated boxes and selected candidates.
grid=defaultdict(list); cell=256
def cells(b):
 x,y,w,h=b
 for i in range(int(x//cell),int((x+w)//cell)+1):
  for j in range(int(y//cell),int((y+h)//cell)+1):yield i,j
def add(b):
 for k in cells(b):grid[k].append(b)
def duplicate(b):
 x,y,w,h=b
 for k in cells(b):
  for X,Y,U,V in grid[k]:
   inter=max(0,min(x+w,X+U)-max(x,X))*max(0,min(y+h,Y+V)-max(y,Y))
   if inter/(w*h+U*V-inter)>=.5:return True
 return False
for b in img['boxes']:
 if min(b['bbox'][2:])>0:add(b['bbox'])
for folder in a.exclude_reviews:
 for line in (folder/'candidates.jsonl').read_text().splitlines():
  r=json.loads(line)
  if r['image_name']==name:
   assert r['original_image']==img['path']
   add(r['bbox'])
files=sorted(a.run.glob('tiles/*/b_pool.json'));assert files,'No b_pool.json';rng=random.Random(a.seed);rng.shuffle(files)
# Verify run provenance manually before invoking; box_global is original-image xywh.
try: im=tifffile.memmap(img['path'],mode='r')
except ValueError: im=tifffile.imread(img['path'],out='memmap')
assert im.shape==(H,W),im.shape
assert im.dtype==np.uint8, f'Expected uint8 TIFF, got {im.dtype}; verify original conversion first'
out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
for d in ('raw','boxed','montages'):(out/d).mkdir()
(out/'confirmed_no.txt').touch(); n=0; page=[]; page_num=0
def flush():
 global page_num
 if not page:return
 page_num+=1; canvas=Image.new('RGB',(5*256,math.ceil(len(page)/5)*280),(30,30,30));draw=ImageDraw.Draw(canvas)
 for i,(rid,fp) in enumerate(page):
  with Image.open(fp) as source: thumb=source.copy()
  thumb.thumbnail((250,250)); x=i%5*256;y=i//5*280;canvas.paste(thumb,(x+(256-thumb.width)//2,y));draw.text((x+8,y+254),rid,fill='white')
 canvas.save(out/'montages'/f'batch_{page_num:03d}.png');page.clear()
with (out/'candidates.jsonl').open('x') as f:
 for file in files:
  data=json.loads(file.read_text()); boxes=data['boxes'];rng.shuffle(boxes); per_tile=0
  for b in boxes:
   if b.get('truncated') is not False:continue
   if a.source=='outside' and b.get('in_topk') is not False:continue
   if a.source=='inside' and b.get('in_topk') is not True:continue
   bb=b.get('box_global');
   if not isinstance(bb,list) or len(bb)!=4:continue
   x,y,w,h=map(float,bb);bb=[x,y,w,h]
   if not all(map(math.isfinite,bb)) or min(w,h)<a.min_side or max(w,h)>a.max_side or x<0 or y<0 or x+w>W or y+h>H:continue
   if partition(bb)!='train' or duplicate(bb):continue
   x0,y0,x1,y1=crop_bounds(bb); roi=Image.fromarray(np.asarray(im[y0:y1,x0:x1]).copy());n+=1;rid=f'N{n:06d}';raw=out/'raw'/f'{rid}.png';roi.save(raw);boxed=roi.convert('RGB');draw=ImageDraw.Draw(boxed);draw.rectangle((x-x0,y-y0,x+w-x0-1,y+h-y0-1),outline='yellow',width=max(1,round(max(w,h)/180)));fp=out/'boxed'/f'{rid}.png';boxed.save(fp)
   rec=dict(id=rid,image_name=name,original_image=img['path'],bbox=bb,crop_xyxy=[x0,y0,x1,y1],partition='train',pool=str(file.resolve()),rank=b.get('rank'),generator=b.get('gen'),raw=str(raw),boxed=str(fp),sha256=hashlib.sha256(raw.read_bytes()).hexdigest());f.write(json.dumps(rec)+'\n');f.flush();add(bb);page.append((rid,fp));per_tile+=1
   if len(page)==50:flush()
   if n>=a.count or per_tile>=5:break
  if n>=a.count:break
flush();print('Extracted',n,'requested',a.count,'output',out)
