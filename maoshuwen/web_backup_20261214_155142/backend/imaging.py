"""Pure image geometry and disk reads, shared by API and model subprocesses."""
import math
import secrets
from pathlib import Path
import numpy as np
import tifffile
from PIL import Image, ImageDraw

def open_gray(path):
    path=Path(path)
    if path.suffix=='.npy': return np.load(path,mmap_mode='r')
    if path.suffix.lower() in ('.tif','.tiff'):
        return tifffile.memmap(path,mode='r')
    with Image.open(path) as im: return np.array(im)

def verify_source(row):
    stat=Path(row['path']).stat()
    if stat.st_size!=row['file_size'] or stat.st_mtime_ns!=row['file_mtime']:
        raise ValueError('原图已变化，请重新导入，不能继续使用旧候选')

def axis(length,size=1024,overlap=256):
    starts=list(range(0,max(length-size,0)+1,size-overlap))
    if starts[-1]+size<length: starts.append(length-size)
    edges=[0]+[(min(s+size,length)+n)//2 for s,n in zip(starts,starts[1:])]+[length]
    return starts,edges

def grid(width,height,size=1024,overlap=256):
    if width<=0 or height<=0 or size<=0 or not 0<=overlap<size:
        raise ValueError('图像和图块尺寸必须为正，且 0 ≤ 重叠 < 图块边长')
    xs,ex=axis(width,size,overlap);ys,ey=axis(height,size,overlap)
    result=[]
    for r,y in enumerate(ys):
        for c,x in enumerate(xs):
            result.append(dict(idx=len(result),x=x,y=y,w=min(size,width-x),h=min(size,height-y),vx0=ex[c],vy0=ey[r],vx1=ex[c+1],vy1=ey[r+1]))
    return result

def eligible(b,t,edge=3):
    x,y,w,h=(b[k] for k in ('x','y','w','h'))
    return (t['vx0']<=x+w/2<t['vx1'] and t['vy0']<=y+h/2<t['vy1']
            and x>t['x']+edge and y>t['y']+edge and x+w<t['x']+t['w']-edge and y+h<t['y']+t['h']-edge)

def crop(gray,box,tile=None):
    x,y,w,h=(box[k] for k in ('x','y','w','h'))
    lo_x,lo_y=(tile['x'],tile['y']) if tile else (0,0)
    hi_x,hi_y=(tile['x']+tile['w'],tile['y']+tile['h']) if tile else (gray.shape[1],gray.shape[0])
    x0=max(lo_x,math.floor(x-w*.25));y0=max(lo_y,math.floor(y-h*.25))
    x1=min(hi_x,math.ceil(x+w*1.25));y1=min(hi_y,math.ceil(y+h*1.25))
    if x1-x0<64: x0=max(lo_x,int(x+w/2)-32);x1=min(hi_x,x0+64)
    if y1-y0<64: y0=max(lo_y,int(y+h/2)-32);y1=min(hi_y,y0+64)
    return np.ascontiguousarray(gray[y0:y1,x0:x1]),(x-x0,y-y0,w,h)

def review_crop(gray,box,tile):
    """Wider annotation context; the model-facing crop() recipe stays independent."""
    x,y,w,h=(box[k] for k in ('x','y','w','h'))
    width=min(tile['w'],max(512,math.ceil(w*3)))
    height=min(tile['h'],max(512,math.ceil(h*3)))
    x0=max(tile['x'],min(math.floor(x+w/2-width/2),tile['x']+tile['w']-width))
    y0=max(tile['y'],min(math.floor(y+h/2-height/2),tile['y']+tile['h']-height))
    return np.ascontiguousarray(gray[y0:y0+height,x0:x0+width]),(x-x0,y-y0,w,h)

def web_image(gray,path,max_side=512,box=None,lossless=False,box_color='#53bfb3'):
    im=Image.fromarray(np.asarray(gray)).convert('RGB')
    scale=min(1,max_side/max(im.size)) if max_side else 1
    if scale<1: im=im.resize((max(1,round(im.width*scale)),max(1,round(im.height*scale))))
    if box:
        x,y,w,h=box
        ImageDraw.Draw(im).rectangle((x*scale,y*scale,(x+w)*scale,(y+h)*scale),outline=box_color,width=2)
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.'+secrets.token_hex(4)+'.tmp')
    if lossless: im.save(tmp,format='PNG')
    else: im.save(tmp,format='WEBP',quality=88)
    tmp.replace(path)
    return path
