#!/usr/bin/env python3
"""Build a new EM manifest from human-reviewed negatives. Never overwrite V2.
Run --inspect first. Unsupported schemas fail closed rather than guessing labels.
"""
import argparse, copy, hashlib, json, math, os, re, sys
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent

def readj(p): return json.loads(p.read_text())
def rows(p):
    with p.open() as f: return [json.loads(s) for s in f if s.strip()]
def die(msg): raise SystemExit('ERROR: '+str(msg))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def pick(d, keys):
    for k in keys:
        if k in d and d[k] is not None: return d[k]
    return None

def field(r): return r['request']['fields'][0]['id']
def part(r): return r['partition']
def answer(r):
    # Recognize explicit scalar A/B values in common answer containers.
    found=[]
    def walk(v,path=()):
        if isinstance(v,dict):
            for k,x in v.items(): walk(x,path+(k,))
        elif isinstance(v,list):
            for i,x in enumerate(v): walk(x,path+(str(i),))
        elif v in ('A','B') and path and any(k.lower() in ('answer','answers','target','targets','label','labels','gold','expected','ground_truth','value','gt','response','reference','expected_answer') for k in path) and not any(k in ('choices','options','request') for k in path): found.append(v)
    walk(r)
    if not found or len(set(found))!=1: die('Cannot establish ground truth for '+str(r.get('id'))+'; use --inspect and adapt answer() to real schema.')
    return found[0]

def stats(rr): return Counter((part(r),field(r),answer(r)) for r in rr)
def image_path(v):
    if isinstance(v,str): return v if re.search(r'\.(png|jpg|jpeg|tif|tiff|webp)$',v,re.I) else None
    if isinstance(v,dict):
        for k in ('image','path','image_path','file','file_name','uri','roi_path','raw_path','raw'):
            if k in v:
                x=image_path(v[k]);
                if x: return x
    return None

def flatten(v):
    if isinstance(v,dict):
        for x in v.values(): yield from flatten(x)
    elif isinstance(v,list):
        for x in v: yield from flatten(x)
    else: yield v

def box(v):
    if not isinstance(v,(list,tuple)) or len(v)!=4: die('Expected xywh bbox: '+str(v))
    x,y,w,h=map(float,v)
    if not all(map(math.isfinite,(x,y,w,h))) or min(w,h)<=0: die('Invalid bbox '+str(v))
    return x,y,w,h

def iou(a,b):
    x,y,w,h=a; X,Y,W,H=b
    z=max(0,min(x+w,X+W)-max(x,X))*max(0,min(y+h,Y+H)-max(y,Y))
    return z/(w*h+W*H-z)

def resolved(s):
    p=Path(s); return (p if p.is_absolute() else BASE/p).resolve()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reviews',nargs='+',required=True,type=Path)
    p.add_argument('--ratio',type=float,default=2)
    p.add_argument('--version',default='em_domain_v3_ratio2')
    p.add_argument('--base-version',default='em_domain_v2_mixed')
    p.add_argument('--inspect',action='store_true')
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--verify-existing-files',action='store_true',help='Optional full byte-hash audit of existing ROI files (slow)')
    p.add_argument('--allow-shortfall',action='store_true',help='Only use with a distinct version name, e.g. ratio212')
    a=p.parse_args(); os.chdir(BASE)
    if not math.isfinite(a.ratio) or a.ratio<=0: die('ratio must be positive')
    for v in (a.version,a.base_version):
        if not re.fullmatch(r'[A-Za-z0-9_-]+',v): die('Invalid version name')
    m=BASE/'data/manifests'; src=m/(a.base_version+'.jsonl'); im=m/(a.base_version+'-images.json')
    if not src.exists(): die(src)
    rr=rows(src); review=[(d.resolve(),rows(d/'candidates.jsonl')) for d in a.reviews]
    if a.inspect:
        print('Manifest example:',json.dumps(next(r for r in rr if field(r)=='present' and part(r)=='train'),ensure_ascii=False,indent=2))
        print('Images companion exists:',im.exists())
        if im.exists():
            x=readj(im); print('Images type:',type(x).__name__)
            print('Images example:',json.dumps(next(iter(x.items())) if isinstance(x,dict) else x[:1],ensure_ascii=False)[:6000])
        for d,rs in review: print('Candidate example:',d,json.dumps(rs[:1],ensure_ascii=False,indent=2))
        return
    st=stats(rr); print('Original:',dict(st),flush=True)
    pos=st['train','present','A']; neg=st['train','present','B']; need=max(0,math.ceil(pos/a.ratio)-neg)
    if not pos or not neg: die('Missing original positive or negative records')
    if im.exists(): images=readj(im)
    else: die('Missing V2 images companion: '+str(im))
    if not isinstance(images,dict) or not isinstance(images.get('images'),dict): die('Expected images companion {images: {decision_id: metadata}}')
    idx=images['images']
    for row in rr:
        meta=idx.get(row['id'])
        if not isinstance(meta,dict) or set(meta)!={'sha256'} or meta['sha256']!=row['sha256']:
            die('Unexpected companion metadata for '+row['id'])
    template=next(r for r in rr if part(r)=='train' and field(r)=='present' and answer(r)=='B')
    tid=template['id']; companion=idx[tid]
    oldpath=template['image']; oldfile=resolved(oldpath)
    if not oldfile.is_file(): die('Template ROI not found: '+str(oldfile))
    print('Companion metadata validated; checking template hash...',flush=True)
    hashlen=len(template['sha256'])
    if hashlen not in (16,64): die('Unexpected hash length')
    if sha(oldfile)[:hashlen]!=template['sha256']: die('Original hash is not SHA256 file-byte prefix; verify hash convention before building')
    regions=readj(BASE/'data/negative_review/spatial_regions.json')
    # Existing manifest hashes use the verified SHA256 prefix convention.
    # Avoid reopening thousands of unchanged files on shared storage by default.
    knownprefix=set()
    oldfiles={}
    for row in rr:
        h=row['sha256']
        if not isinstance(h,str) or len(h)!=hashlen or not re.fullmatch(r'[0-9a-fA-F]+',h):
            die('Unexpected existing hash: '+row['id'])
        knownprefix.add(h.lower())
        path=row['image']
        if path in oldfiles and oldfiles[path]!=h: die('Conflicting hashes for '+path)
        oldfiles[path]=h
    print(f'Existing ROI index: {len(oldfiles)} paths; {len(knownprefix)} hash prefixes',flush=True)
    if a.verify_existing_files:
        for i,(path,h) in enumerate(oldfiles.items(),1):
            f=resolved(path)
            if not f.is_file() or sha(f)[:hashlen]!=h: die('Existing ROI missing or hash mismatch: '+path)
            if i%100==0 or i==len(oldfiles): print(f'Existing ROI audit: {i}/{len(oldfiles)}',flush=True)
    print('Checking reviewed negatives...',flush=True)
    knownhash=set()
    accepted=[]; seen=defaultdict(list); rejected=Counter()
    for d,rs in review:
        ids={str(pick(r,('id','review_id','candidate_id','uid'))):r for r in rs}
        if 'None' in ids or len(ids)!=len(rs): die('Missing/duplicate candidate IDs in '+str(d))
        confirmed=set((d/'confirmed_no.txt').read_text().split())
        present=d/'confirmed_present.txt'
        if present.exists() and confirmed.intersection(present.read_text().split()): die('Conflicting human labels in '+str(d))
        print(f'Batch {d.name}: {len(confirmed)} confirmed No',flush=True)
        for i,cid in enumerate(sorted(confirmed),1):
            if i==1 or i%50==0 or i==len(confirmed): print(f'{d.name}: checking {i}/{len(confirmed)}; accepted so far={len(accepted)}',flush=True)
            if cid not in ids: die('Unknown confirmed ID '+cid)
            r=ids[cid]; f=d/'raw'/(cid+'.png')
            if not f.is_file(): die('Missing raw ROI '+str(f))
            source=pick(r,('image_name','source_image','image_id','source_name','image','name','image_path','source_path','original_image','original_path'))
            if isinstance(source,dict): source=pick(source,('name','path','id'))
            matches=[(k,v) for k,v in regions.items() if source in (k,v.get('path'))]
            if len(matches)!=1: die('Cannot identify source image for '+cid+'; run --inspect')
            name,reg=matches[0]
            b=box(pick(r,('box_global','bbox_global','bbox_xywh','bbox','box')))
            x,y,w,h=b; W,H=reg['size']; lo,hi=reg['regions']['train']
            if reg['axis']!='x': die('Unsupported spatial axis')
            pad=int(max(w,h)*.25)
            expected=[max(0,int(x-pad)),max(0,int(y-pad)),min(W,int(x+w+pad)),min(H,int(y+h+pad))]
            if r.get('original_image')!=reg['path'] or r.get('partition')!='train' or r.get('crop_xyxy')!=expected or resolved(r['raw'])!=f.resolve():
                die('Candidate provenance/crop mismatch: '+str(d)+'/'+cid)
            if x<0 or y<0 or x+w>W or y+h>H or expected[0]<lo or expected[2]>hi:
                rejected['outside_train']+=1; continue
            hsh=sha(f)
            if hsh!=r.get('sha256'): die('Raw SHA256 mismatch: '+str(f))
            from PIL import Image
            with Image.open(f) as z:
                if z.size!=(expected[2]-expected[0],expected[3]-expected[1]) or z.mode!='L': die('Unexpected raw ROI geometry/mode: '+str(f))
                z.verify()
            if hsh in knownhash or hsh[:hashlen] in knownprefix: rejected['duplicate_hash']+=1; continue
            if any(iou(b,z)>=.5 for z in seen[name]): rejected['duplicate_bbox']+=1; continue
            knownhash.add(hsh); seen[name].append(b); accepted.append((d,cid,r,f,hsh,name,b))
    print('Required:',need,'Eligible:',len(accepted),'Rejected:',dict(rejected))
    if len(accepted)<need and not a.allow_shortfall: die('Not enough eligible No: short by '+str(need-len(accepted)))
    if len(accepted)<need and 'ratio2' in a.version and not 'approx' in a.version: die('Use an explicitly approximate version name for shortfall')
    if a.version==a.base_version: die('Output version must differ from base version')
    if need and not accepted: die('No eligible new negatives')
    selected=accepted[:need]; print('Selected:',len(selected),'Final positive:negative:',pos/(neg+len(selected)))
    # Construct exactly the single-question schema supplied by the dataset owner.
    allowed={'id','partition','sha256','image','abstention_cause','target_probs','request','target'}
    if set(template)!=allowed: die('Unexpected negative template keys: '+str(set(template)))
    newrr=list(rr); newimages=copy.deepcopy(images)
    for d,cid,r,f,hsh,name,b in selected:
        nid='review_no_'+hashlib.sha256((name+str(b)+hsh).encode()).hexdigest()[:24]+'_present'
        nr=copy.deepcopy(template)
        nr.update(id=nid,partition='train',sha256=hsh[:hashlen],image=str(f),target='B',target_probs=None,abstention_cause=None)
        nr['request']['request_id']=nid
        newrr.append(nr); newimages['images'][nid]={'sha256':nr['sha256']}
    if any(newimages['images'][r['id']]['sha256']!=r['sha256'] for r in newrr): die('Companion mismatch')
    if len({r['id'] for r in newrr})!=len(newrr): die('Duplicate record IDs')
    assert [r for r in rr if part(r)!='train']==[r for r in newrr if part(r)!='train']
    print('Final:',dict(stats(newrr)))
    if a.dry_run: return
    dest=m/(a.version+'.jsonl'); desti=m/(a.version+'-images.json'); audit=m/(a.version+'-review-audit.json')
    for f in (dest,desti,audit):
        if f.exists(): die('Refusing to overwrite '+str(f))
    # Exclusive creation; clean up only files created by this invocation on failure.
    created=[]
    try:
        for f,obj,islines in [(dest,newrr,True),(desti,newimages,False),(audit,{'base':a.base_version,'ratio_requested':a.ratio,'selected':[{'review':str(d),'id':c,'source':n,'bbox':b,'sha256':h} for d,c,r,f,h,n,b in selected],'rejected':dict(rejected)},False)]:
            with f.open('x') as stream:
                created.append(f)
                if islines:
                    for r in obj: stream.write(json.dumps(r,ensure_ascii=False)+'\n')
                else: json.dump(obj,stream,ensure_ascii=False,indent=2)
    except BaseException:
        for f in created: f.unlink(missing_ok=True)
        raise
    print('Final:',dict(stats(newrr))); print('Saved:',dest,desti,audit)

if __name__=='__main__': main()
