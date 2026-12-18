#!/usr/bin/env python3
"""Compare two imajev adapters using the native decision inference path."""
import argparse
import gc
import json
import os
import sys
from collections import defaultdict, Counter
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--imajev-root', type=Path, default=BASE.parent/'yuxuan/imajev')
    p.add_argument('--model', type=Path)
    p.add_argument('--old-adapter', type=Path, default=BASE/'adapters/imajev-4b')
    p.add_argument('--new-adapter', type=Path, default=BASE/'adapters/imajev-4b-em/best')
    p.add_argument('--version', default='em_domain_v1')
    p.add_argument('--partition', choices=['train','dev','test'], default='dev')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--limit', type=int, default=0, help='Maximum records per question type; 0 means all')
    p.add_argument('--pixels', type=int)
    p.add_argument('--max-length', type=int)
    p.add_argument('--reject-no-score', type=float, default=.9)
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    if a.limit < 0 or not 0 <= a.reject_no_score <= 1: p.error('invalid limit or threshold')
    os.chdir(BASE)
    root = a.imajev_root.resolve()
    sys.path[:0] = [str(BASE/'scripts'),str(root/'src'),str(root/'scripts')]
    os.environ.setdefault('HF_HUB_OFFLINE','1')
    os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
    import torch
    from peft import PeftModel
    from PIL import Image, ImageDraw
    from torch_decision import TorchDecision
    from decision_data import load_records, load_image, pixel_budget, render
    from vision_decision.contracts import UNKNOWN
    from vision_decision.scoring import key, result_from_logits
    model = a.model
    if model is None:
        meta = json.loads((root/'artifacts/model-qwen4b.json').read_text())
        model = root/'.cache/huggingface/hub'/('models--'+meta['repo'].replace('/','--'))/'snapshots'/meta['revision']
    model = model.resolve()
    adapters = {'old':a.old_adapter.resolve(),'new':a.new_adapter.resolve()}
    for f in [model/'config.json',BASE/'data/manifests'/f'{a.version}.jsonl',*[d/f for d in adapters.values() for f in ('adapter_config.json','adapter_model.safetensors','decision_readout.json','decision_readout.safetensors')]]:
        if not f.is_file(): raise FileNotFoundError(f)
    cfg_path = adapters['new'].parent/'config.json'
    cfg = json.loads(cfg_path.read_text()) if cfg_path.is_file() else {}
    pixels = a.pixels if a.pixels is not None else cfg.get('pixels',400000)
    max_length = a.max_length if a.max_length is not None else cfg.get('max_length',4096)
    groups = defaultdict(list)
    seen = set()
    for r in load_records(a.partition,a.version):
        field = r['request']['fields'][0]['id']
        rid = (field,r['id'])
        if rid in seen: raise ValueError(f'Duplicate record: {rid}')
        seen.add(rid)
        if not r['images']: raise ValueError(f'Missing image: {rid}')
        groups[field].append(r)
    if not groups: raise ValueError(f'No records in {a.partition}')
    rows = [r for group in groups.values() for r in (group[:a.limit] if a.limit else group)]
    out = (a.output or BASE/'outputs/compare'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')).resolve()
    out.mkdir(parents=True,exist_ok=False)
    print(f'Model: {model}\nPartition: {a.partition}; pixels={pixels}; max_length={max_length}\nOutput: {out}',flush=True)
    print('Selected:',dict(Counter(r['request']['fields'][0]['id'] for r in rows)),flush=True)
    def run(name,adapter):
        print(f'Loading {name}: {adapter}',flush=True)
        engine = TorchDecision(str(model),a.device,max_length=max_length)
        engine.model = PeftModel.from_pretrained(engine.model,str(adapter),is_trainable=False).eval()
        if not engine.enable_readout(str(adapter),trainable=False): raise RuntimeError('Readout not loaded')
        engine.readout.eval()
        print(f'Layout={engine.prompt_layout}; codes={engine.codes}',flush=True)
        results = {}
        with torch.inference_mode(), (out/f'{name}_predictions.jsonl').open('w') as f:
            for i,r in enumerate(rows,1):
                field = r['request']['fields'][0]['id']
                header,choices,texts,_ = render(r,layout=engine.prompt_layout)
                images = [load_image(x['image'],pixel_budget(r,pixels)) for x in r['images']]
                labels = engine.labels(len(choices),len(images))
                prompt = header+'\n'.join(f'{l}: {t}' for l,t in zip(labels,texts))
                _,inputs,ids = engine.prepare(images,prompt,labels)
                if engine._readout_indices(ids) is None: raise RuntimeError(f'Readout code mismatch: {r["id"]}')
                logits = engine.candidate_logits(inputs,ids).float().cpu().tolist()
                result = result_from_logits(choices,logits,ids)
                item = dict(id=r['id'],field=field,gt=UNKNOWN if r['target'] is None else key(r['target']),pred=UNKNOWN if result.status=='abstained' else key(result.value),scores=result.scores,raw_logits=result.raw_logits,roi_path=r['images'][0]['image'])
                results[(field,r['id'])] = item
                f.write(json.dumps(item,ensure_ascii=False)+'\n');f.flush()
                if i%25==0 or i==len(rows): print(f'{name}: {i}/{len(rows)}',flush=True)
        return results
    old = run('old',adapters['old'])
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    new = run('new',adapters['new'])
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    if old.keys()!=new.keys(): raise RuntimeError('Unpaired predictions')
    def metrics(items,classes):
        columns=sorted(set(classes)|{x['pred'] for x in items})
        cm={c:{k:0 for k in columns} for c in classes}
        for x in items: cm[x['gt']][x['pred']]+=1
        f1={}
        for c in classes:
            tp=cm[c][c]; fp=sum(cm[g][c] for g in classes if g!=c); fn=sum(cm[c].values())-tp
            f1[c]=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0
        return dict(n=len(items),accuracy=sum(x['gt']==x['pred'] for x in items)/len(items),macro_f1=sum(f1.values())/len(f1),per_class_f1=f1,cm=cm)
    def filtering(items):
        # Only presence decisions; abstentions and uncertain negatives are retained.
        gt={x['gt'] for x in items}
        if gt <= {'yes','no'}: pos={'yes'}; neg='no'
        elif gt <= {'true','false'}: pos={'true'}; neg='false'
        elif gt <= {'good','bad','no'}: pos={'good','bad'}; neg='no'
        else: return None
        if not gt & pos or neg not in gt: return None
        keep=lambda x: not (x['pred']==neg and x['scores'].get(neg,0)>=a.reject_no_score)
        positives=[x for x in items if x['gt'] in pos]; negatives=[x for x in items if x['gt']==neg]
        kept=sum(map(keep,items)); tp=sum(map(keep,positives))
        return dict(threshold=a.reject_no_score,positive_box_recall=tp/len(positives),negative_rejection_rate=sum(not keep(x) for x in negatives)/len(negatives),reduction_rate=1-kept/len(items),retained_precision=tp/kept if kept else None,kept=kept)
    report={}
    for field in groups:
        report[field]={}
        classes=sorted({x['gt'] for x in old.values() if x['field']==field})
        for name,results in [('old',old),('new',new)]:
            items=[x for x in results.values() if x['field']==field]
            m=metrics(items,classes)
            if field=='present' or set(classes)=={'good','bad','no'}: m['filtering']=filtering(items)
            report[field][name]=m
            print(field,name,json.dumps(m,ensure_ascii=False),flush=True)
    (out/'metrics.json').write_text(json.dumps(dict(partition=a.partition,version=a.version,score_semantics='uncalibrated_normalized_scores',model=str(model),adapters={k:str(v) for k,v in adapters.items()},pixels=pixels,max_length=max_length,limit=a.limit,metrics=report),indent=2,ensure_ascii=False))
    divergence=out/'compare_divergence';divergence.mkdir()
    count=0
    for k,x in old.items():
        y=new[k]
        if x['pred']==y['pred']: continue
        count+=1
        with Image.open(x['roi_path']) as im: roi=im.convert('RGB')
        roi.thumbnail((768,768))
        w,h=roi.size
        canvas=Image.new('RGB',(max(w,480),h+110),(35,35,35));canvas.paste(roi,(0,0))
        draw=ImageDraw.Draw(canvas)
        for i,(s,color) in enumerate([(f"Task: {x['field']} | GT: {x['gt']}",'yellow'),(f"Old: {x['pred']} | score: {x['scores'].get(x['pred'],0):.3f}",'cyan'),(f"New: {y['pred']} | score: {y['scores'].get(y['pred'],0):.3f}",'lightgreen')]):
            draw.text((10,h+10+28*i),s,fill=color)
        canvas.save(divergence/f'{count:06d}.png')
        with (out/'divergence.jsonl').open('a') as f: f.write(json.dumps(dict(image=f'{count:06d}.png',old=x,new=y),ensure_ascii=False)+'\n')
    print(f'Done: {count} disagreements. Results: {out}',flush=True)

if __name__=='__main__': main()
