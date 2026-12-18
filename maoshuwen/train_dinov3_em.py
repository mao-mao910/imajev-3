import argparse, json, random, hashlib
from pathlib import Path
from datetime import datetime
from collections import Counter
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import timm
from timm.data import resolve_model_data_config
from torchvision import transforms as T
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, average_precision_score, roc_auc_score

p=argparse.ArgumentParser()
p.add_argument('--manifest',default='data/manifests/em_domain_v1.jsonl')
p.add_argument('--model',default='vit_base_patch16_dinov3.lvd1689m')
p.add_argument('--output',default=None)
p.add_argument('--device',default='cuda:0')
p.add_argument('--epochs',type=int,default=20)
p.add_argument('--lr',type=float,default=1e-3)
p.add_argument('--batch-size',type=int,default=16)
p.add_argument('--workers',type=int,default=4)
p.add_argument('--seed',type=int,default=42)
p.add_argument('--weighted',action='store_true')
p.add_argument('--size',type=int,default=224)
a=p.parse_args()
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(a.seed)
root=Path.cwd(); manifest=Path(a.manifest).resolve()
out=Path(a.output or ('outputs/dinov3/'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')))
out.mkdir(parents=True,exist_ok=False)
rows={}
for line in manifest.read_text().splitlines():
    if not line.strip(): continue
    r=json.loads(line); task=r['request']['fields'][0]['id']
    if task not in ('present','quality'): continue
    suffix='_'+task
    assert r['id'].endswith(suffix),r['id']
    key=r['id'][:-len(suffix)]
    g=rows.setdefault(key,{})
    if task in g: raise ValueError(f'duplicate {key} {task}')
    g[task]=r
splits={'train':[],'dev':[]}
for key,g in rows.items():
    r=g['present']; q=g.get('quality'); y=r['target']; part=r['partition']
    if y=='A':
        assert q is not None and q['partition']==part and q['image']==r['image'] and q['target'] in ('A','B'),key
        label=0 if q['target']=='A' else 1
    elif y=='B':
        assert q is None,key
        label=2
    else: raise ValueError(key)
    if part in splits: splits[part].append((key,str((root/Path(r['image'])).resolve()),label))
for part,rs in splits.items():
    print(part,len(rs),Counter(x[2] for x in rs),flush=True)
    assert rs and all(Path(x[1]).is_file() for x in rs),part
assert not ({x[1] for x in splits['train']} & {x[1] for x in splits['dev']})
backbone=timm.create_model(a.model,pretrained=True,num_classes=0,global_pool='token')
config=resolve_model_data_config(backbone)
# Resize with padding to retain aspect ratio and all ROI content; no random crop.
class Letterbox:
    def __call__(self,im):
        from PIL import ImageOps
        im=ImageOps.contain(im,(a.size,a.size),Image.Resampling.BICUBIC)
        canvas=Image.new('RGB',(a.size,a.size),(128,128,128)); canvas.paste(im,((a.size-im.width)//2,(a.size-im.height)//2)); return canvas
transform=T.Compose([Letterbox(),T.ToTensor(),T.Normalize(config['mean'],config['std'])])
class ROIs(Dataset):
    def __init__(self,rs): self.rs=rs
    def __len__(self): return len(self.rs)
    def __getitem__(self,i):
        k,path,y=self.rs[i]
        with Image.open(path) as im: x=transform(im.convert('RGB'))
        return x,y,k,path
loaders={k:DataLoader(ROIs(v),batch_size=a.batch_size,shuffle=(k=='train'),num_workers=a.workers,pin_memory=a.device.startswith('cuda')) for k,v in splits.items()}
backbone.requires_grad_(False); backbone.eval().to(a.device)
head=nn.Linear(backbone.num_features,3).to(a.device)
opt=torch.optim.AdamW(head.parameters(),lr=a.lr)
counts=np.bincount([x[2] for x in splits['train']],minlength=3)
assert (counts>0).all()
weights=torch.tensor(counts.sum()/(3*counts),dtype=torch.float32,device=a.device) if a.weighted else None
lossfn=nn.CrossEntropyLoss(weight=weights)
(out/'config.json').write_text(json.dumps(dict(vars(a),manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),data_config=config,classes=['good','bad','no'],resize='letterbox_gray128',train_counts=counts.tolist(),timm_version=timm.__version__),indent=2))
# save frozen backbone once, so deployment can reproduce without downloading again
# plus separate head checkpoint for each selected epoch
torch.save(backbone.state_dict(),out/'backbone.pt')
def evaluate():
    head.eval(); ys=[]; ps=[]; records=[]; total=0
    with torch.no_grad():
        for x,y,ids,paths in loaders['dev']:
            z=head(backbone(x.to(a.device))); total+=nn.functional.cross_entropy(z,y.to(a.device),reduction='sum').item()
            probs=z.softmax(-1).cpu().numpy(); ys.extend(y.tolist()); ps.extend(probs.tolist())
            for k,path,t,s in zip(ids,paths,y.tolist(),probs.tolist()): records.append(dict(id=k,roi_path=path,gt=t,pred=int(np.argmax(s)),scores=dict(zip(['good','bad','no'],s))))
    y=np.array(ys); s=np.array(ps); pred=s.argmax(1); present=y!=2; q=present; pscore=s[:,0]+s[:,1]; pp=pscore>=s[:,2]; qp=s[q,0]>=s[q,1]; qy=y[q]==0
    m=dict(dev_loss=total/len(y),accuracy=accuracy_score(y,pred),macro_f1=f1_score(y,pred,labels=[0,1,2],average='macro',zero_division=0),cm=confusion_matrix(y,pred,labels=[0,1,2]).tolist(),present_accuracy=accuracy_score(present,pp),present_macro_f1=f1_score(present,pp,average='macro',zero_division=0),quality_accuracy=accuracy_score(qy,qp),quality_macro_f1=f1_score(qy,qp,average='macro',zero_division=0),present_auc=roc_auc_score(present,pscore),present_ap=average_precision_score(present,pscore))
    for target in (.95,.98,.99):
        # retain scores >= threshold, choose highest threshold satisfying recall (ties retained)
        pos=np.sort(pscore[present])[::-1]; threshold=pos[int(np.ceil(target*len(pos)))-1]; keep=pscore>=threshold
        m[f'reduction_at_{int(target*100)}_recall']=float((~keep).mean()); m[f'threshold_{int(target*100)}']=float(threshold)
    return m,records
best=-1
for epoch in range(1,a.epochs+1):
    head.train(); backbone.eval(); total=0; n=0
    for x,y,_,_ in loaders['train']:
        x=x.to(a.device); y=y.to(a.device)
        with torch.no_grad(): feat=backbone(x)
        loss=lossfn(head(feat),y); opt.zero_grad(); loss.backward(); opt.step(); total+=loss.item()*len(y); n+=len(y)
    m,records=evaluate(); m.update(epoch=epoch,train_loss=total/n)
    print(json.dumps(m),flush=True)
    with (out/'log.jsonl').open('a') as f: f.write(json.dumps(m)+'\n')
    state=dict(epoch=epoch,head=head.state_dict(),optimizer=opt.state_dict(),metrics=m)
    torch.save(state,out/'last.pt')
    if m['macro_f1']>best:
        best=m['macro_f1']; torch.save(state,out/'best.pt'); (out/'metrics.json').write_text(json.dumps(m,indent=2)); (out/'dev_predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
print('Results:',out.resolve(),flush=True)
