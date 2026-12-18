"""Persistent SQLite queue worker. One CPU lane and one GPU lane, no broker."""
import argparse
import fcntl
import json
import os
import selectors
import signal
import subprocess
import sys
import time
import traceback
import zipfile
from pathlib import Path
import numpy as np
import tifffile
from PIL import Image
from backend import db,imaging,settings
from backend.config import DATA,ROOT,MODEL_PYTHONS,DEVICE,prepare_dirs

class Cancelled(Exception): pass

def check_cancel(jid):
    if db.one('SELECT cancel_requested FROM jobs WHERE id=?',(jid,))['cancel_requested']: raise Cancelled()

def progress(jid,stage,completed,total,counts=None):
    db.execute('UPDATE jobs SET stage=?,completed=?,total=?,counts=COALESCE(?,counts),updated_at=? WHERE id=?',
               (stage,completed,total,db.encode(counts) if counts is not None else None,db.now(),jid))

class ModelClient:
    def __init__(self,kind,jid,log,params=None):
        self.jid=jid;self.log=log;self.buffer=b''
        params=params or {}
        env=os.environ.copy()
        env.update(PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONUNBUFFERED='1',
                   HF_HOME=str(DATA/'cache/huggingface'),TORCH_HOME=str(DATA/'cache/torch'),TRITON_CACHE_DIR=str(DATA/'cache/triton'),CUDA_CACHE_PATH=str(DATA/'cache/cuda'))
        self.proc=subprocess.Popen([MODEL_PYTHONS[kind],'-u','-m','workers.model_cli',kind,'--device',params.get('device',DEVICE),'--params',db.encode(params)],cwd=ROOT,env=env,
                                   stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,bufsize=0)
        self.selector=selectors.DefaultSelector();self.selector.register(self.proc.stdout,selectors.EVENT_READ)
        try:
            if not self.read().get('ready'): raise RuntimeError('模型未就绪')
        except BaseException:
            self.close();raise

    def read(self):
        while True:
            while b'\n' in self.buffer:
                line,self.buffer=self.buffer.split(b'\n',1)
                if line.startswith(b'@@'):return json.loads(line[2:])
                self.log.write(line+b'\n');self.log.flush()
            check_cancel(self.jid)
            if self.selector.select(1):
                part=os.read(self.proc.stdout.fileno(),65536)
                if not part: raise RuntimeError(f'模型进程退出，返回码 {self.proc.wait()}，请查看任务日志')
                self.buffer+=part
            if self.proc.poll() is not None and not self.buffer: raise RuntimeError(f'模型进程退出：{self.proc.returncode}')

    def ask(self,data):
        self.proc.stdin.write((db.encode(data)+'\n').encode());self.proc.stdin.flush()
        return self.read()

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:self.proc.kill();self.proc.wait()
        self.selector.close()
        for f in (self.proc.stdin,self.proc.stdout):
            if f:f.close()

def prepare(job,log):
    image=db.one('SELECT * FROM images WHERE id=?',(job['image_id'],));imaging.verify_source(image)
    progress(job['id'],'读取图像',0,1)
    source=Path(image['path']);cache=DATA/'previews'/image['id'];cache.mkdir(parents=True,exist_ok=True)
    if source.suffix.lower() in ('.tif','.tiff'):
        with tifffile.TiffFile(source) as tf:
            if len(tf.series)!=1 or len(tf.series[0].shape)!=2 or str(tf.series[0].dtype)!='uint8':raise ValueError('首版需要单张二维 uint8 灰度图像')
        try:gray=tifffile.memmap(source,mode='r');working=str(source)
        except ValueError:
            gray=tifffile.imread(source);working=str(cache/'pixels.npy');np.save(working,gray)
    else:
        with Image.open(source) as im:gray=np.array(im)
        if gray.ndim!=2 or gray.dtype!=np.uint8:raise ValueError('请导入二维 uint8 灰度图像')
        working=str(cache/'pixels.npy');np.save(working,gray)
    check_cancel(job['id'])
    # Strided thumbnail bounds memory even for a multi-gigapixel source.
    stride=max(1,max(gray.shape)//1600)
    imaging.web_image(gray[::stride,::stride],cache/'overview.webp',1200)
    imaging.verify_source(image)
    db.execute("UPDATE images SET working_path=?,width=?,height=?,dtype='uint8' WHERE id=?",(working,gray.shape[1],gray.shape[0],image['id']))
    progress(job['id'],'完成',1,1,{'width':gray.shape[1],'height':gray.shape[0]})

def generate(job,log):
    image=db.one('SELECT * FROM images WHERE id=?',(job['image_id'],));imaging.verify_source(image)
    params=settings.effective_proposal(job['params'])
    with db.tx() as con:
        for t in imaging.grid(image['width'],image['height'],params['tile_size'],params['overlap']):
            con.execute('INSERT OR IGNORE INTO tiles VALUES(?,?,?,?,?,?,?,?,?,?,?)',(f"{job['id']}_t{t['idx']}",job['id'],*[t[k] for k in ('idx','x','y','w','h','vx0','vy0','vx1','vy1')]))
    tiles=db.all('SELECT * FROM tiles WHERE proposal_job_id=? ORDER BY idx',(job['id'],))
    for kind in ('sam','pfrpn'):
        todo=[t for t in tiles if not db.one('SELECT 1 FROM job_units WHERE job_id=? AND unit_key=?',(job['id'],kind+':'+t['id']))]
        progress(job['id'],kind,len(tiles)-len(todo),len(tiles))
        if not todo:continue
        model=ModelClient(kind,job['id'],log,params)
        try:
            for t in todo:
                check_cancel(job['id'])
                raw=model.ask({'path':image['working_path'],'tile':t})['boxes']
                records=[]
                for k,b in enumerate(raw):
                    x=max(0,b['x']);y=max(0,b['y']);w=min(b['w'],t['w']-x);h=min(b['h'],t['h']-y)
                    if w*h<params['min_area'] or w<=0 or h<=0:continue
                    records.append((f"{t['id']}_{kind}_{k}",t['id'],x+t['x'],y+t['y'],w,h,kind,b['score']))
                with db.tx() as con:
                    con.executemany('INSERT INTO proposals VALUES(?,?,?,?,?,?,?,?)',records)
                    con.execute('INSERT INTO job_units VALUES(?,?,?)',(job['id'],kind+':'+t['id'],'done'))
                done=db.one('SELECT count(*) n FROM job_units WHERE job_id=? AND unit_key LIKE ?',(job['id'],kind+':%'))['n']
                count=db.one('SELECT count(*) n FROM proposals p JOIN tiles t ON t.id=p.tile_id WHERE t.proposal_job_id=?',(job['id'],))['n']
                progress(job['id'],kind,done,len(tiles),{'tiles':len(tiles),'raw_boxes':count})
        finally:model.close()
    progress(job['id'],'完成',len(tiles),len(tiles),{'tiles':len(tiles),'raw_boxes':db.one('SELECT count(*) n FROM proposals p JOIN tiles t ON t.id=p.tile_id WHERE t.proposal_job_id=?',(job['id'],))['n']})

def selected_boxes(tile,topk,edge=3):
    boxes=db.all('SELECT * FROM proposals WHERE tile_id=? ORDER BY score DESC,id',(tile['id'],))
    return [b for b in boxes if imaging.eligible(b,tile,edge)][:topk]

def filter_boxes(job,log):
    image=db.one('SELECT * FROM images WHERE id=?',(job['image_id'],));imaging.verify_source(image)
    parent=db.job_view(db.one('SELECT * FROM jobs WHERE id=?',(job['input_job_id'],)))
    tiles=db.all('SELECT * FROM tiles WHERE proposal_job_id=? ORDER BY idx',(parent['id'],))
    source=settings.effective_proposal(parent['params'])
    topk=job['params'].get('topk',source['topk']);edge=job['params'].get('edge',source['edge'])
    total=sum(len(selected_boxes(t,topk,edge)) for t in tiles)
    method=job['params']['method'];done=db.one('SELECT count(*) n FROM filter_results WHERE filter_job_id=?',(job['id'],))['n']
    batch_size=job['params'].get('jev_batch_size',1) if method=='jev' else 1
    kept=db.one('SELECT count(*) n FROM filter_results WHERE filter_job_id=? AND keep=1',(job['id'],))['n']
    progress(job['id'],'加载 '+method,done,total)
    model=None
    try:
        for tile in tiles:
            finished={row['proposal_id'] for row in db.all('''SELECT f.proposal_id FROM filter_results f
              JOIN proposals p ON p.id=f.proposal_id WHERE f.filter_job_id=? AND p.tile_id=?''',(job['id'],tile['id']))}
            pending=[b for b in selected_boxes(tile,topk,edge) if b['id'] not in finished]
            # Similar crop sizes reduce left-padding work without changing the selected set.
            if method=='jev' and batch_size>1:pending.sort(key=lambda b:b['w']*b['h'])
            for start in range(0,len(pending),batch_size):
                batch=pending[start:start+batch_size]
                check_cancel(job['id'])
                if model is None:model=ModelClient(method,job['id'],log,job['params'])
                request={'path':image['working_path'],'tile':tile}
                if method=='jev':
                    answers=model.ask({**request,'boxes':batch})['answers']
                else:
                    answers=[model.ask({**request,'box':batch[0]})]
                if len(answers)!=len(batch):raise ValueError('模型返回数量与送入框数不一致')
                records=[]
                for b,answer in zip(batch,answers):
                    keep=answer['p_yes']>=job['params']['threshold'] if method=='vlm' else answer['keep']
                    records.append((job['id'],b['id'],answer['decision'],int(keep),answer['p_yes']))
                with db.tx() as con:
                    con.executemany('INSERT INTO filter_results VALUES(?,?,?,?,?)',records)
                done+=len(records);kept+=sum(r[3] for r in records)
                if method=='jev' or done%5==0 or done==total:
                    progress(job['id'],method,done,total,{'model_inputs':total,'kept':kept,'tiles':len(tiles)})
    finally:
        if model:model.close()
    kept=db.one('SELECT count(*) n FROM filter_results WHERE filter_job_id=? AND keep=1',(job['id'],))['n']
    nonempty=db.one('SELECT count(DISTINCT p.tile_id) n FROM filter_results f JOIN proposals p ON p.id=f.proposal_id WHERE f.filter_job_id=? AND f.keep=1',(job['id'],))['n']
    progress(job['id'],'完成',done,total,{'model_inputs':total,'kept':kept,'tiles':len(tiles),'assignable_tiles':nonempty})

def stream_array(stream,rows,mapper):
    stream.write('[')
    first=True
    for row in rows:
        if not first:stream.write(',')
        first=False;stream.write(db.encode(mapper(dict(row))))
    stream.write(']')

def export_files(job,log):
    params=job['params'];target=DATA/'exports'/job['id'];target.mkdir(parents=True,exist_ok=True)
    con=db.connect();con.execute('BEGIN')
    try:
        parent=dict(con.execute('SELECT * FROM jobs WHERE id=?',(job['input_job_id'],)).fetchone())
        if params['kind']=='annotation_bundle':
            batch=params['batch_id']
            if not con.execute('SELECT 1 FROM tile_tasks WHERE batch_id=? AND assignee_id IS NOT NULL',(batch,)).fetchone():raise ValueError('还没有分配图块')
            if con.execute("SELECT 1 FROM tile_tasks WHERE batch_id=? AND assignee_id IS NOT NULL AND status!='submitted'",(batch,)).fetchone() or con.execute("SELECT 1 FROM adjudications d JOIN annotations a ON a.id=d.annotation_id JOIN tile_tasks t ON t.id=a.task_id WHERE t.batch_id=? AND t.assignee_id IS NOT NULL AND d.status!='completed'",(batch,)).fetchone():raise ValueError('标注批次尚未全部完成')
        proposal=parent if parent['type']=='proposal' else dict(con.execute('SELECT * FROM jobs WHERE id=?',(parent['input_job_id'],)).fetchone())
        image=dict(con.execute('SELECT * FROM images WHERE id=?',(proposal['image_id'],)).fetchone())
        paths=[]
        raw=target/'proposals.json';paths.append(raw)
        with raw.open('w') as f:
            header={'schema_version':1,'id':proposal['id'],'image_id':image['id'],'size':[image['width'],image['height']]}
            f.write(db.encode(header)[:-1]+',"tiles":')
            stream_array(f,con.execute('SELECT * FROM tiles WHERE proposal_job_id=? ORDER BY idx',(proposal['id'],)),lambda r:{'id':r['id'],'bbox':[r[k] for k in ('x','y','w','h')]})
            f.write(',"boxes":')
            stream_array(f,con.execute('SELECT p.* FROM proposals p JOIN tiles t ON t.id=p.tile_id WHERE t.proposal_job_id=? ORDER BY t.idx,p.id',(proposal['id'],)),lambda r:{'id':r['id'],'tile_id':r['tile_id'],'bbox':[r[k] for k in ('x','y','w','h')],'source':r['generator'],'score':r['score']})
            f.write('}')
        check_cancel(job['id'])
        if parent['type']=='filter':
            filtered=target/'filtered.json';paths.append(filtered);p=json.loads(parent['params'])
            with filtered.open('w') as f:
                header={'schema_version':1,'id':parent['id'],'proposal_id':proposal['id'],'method':p['method']}
                if p['method']=='vlm':header['threshold']=p['threshold']
                f.write(db.encode(header)[:-1]+',"kept":')
                stream_array(f,con.execute('SELECT proposal_id FROM filter_results WHERE filter_job_id=? AND keep=1 ORDER BY proposal_id',(parent['id'],)),lambda r:r['proposal_id']);f.write('}')
        if params['kind']=='annotation_bundle':
            labels=target/'annotations.json';paths.append(labels)
            with labels.open('w') as f:
                f.write(db.encode({'schema_version':1,'batch_id':params['batch_id'],'filter_id':parent['id']})[:-1]+',"labels":')
                def result(r):
                    present=r['judge_present'] if r['present']=='unsure' else r['present'];quality=r['judge_quality'] if r['present']=='unsure' else r['quality']
                    out={'id':r['proposal_id'],'present':present}
                    if present=='yes':out['quality']=quality
                    return out
                stream_array(f,con.execute('''SELECT a.*,d.present judge_present,d.quality judge_quality FROM annotations a JOIN tile_tasks t ON t.id=a.task_id LEFT JOIN adjudications d ON d.annotation_id=a.id WHERE t.batch_id=? AND t.assignee_id IS NOT NULL ORDER BY a.proposal_id''',(params['batch_id'],)),result);f.write('}')
        con.commit()
    finally:con.close()
    check_cancel(job['id'])
    archive=target/'results.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for path in paths:z.write(path,path.name)
    db.execute('UPDATE jobs SET output_path=? WHERE id=?',(str(archive),job['id']))
    progress(job['id'],'完成',1,1)

HANDLERS={'prepare':prepare,'proposal':generate,'filter':filter_boxes,'export':export_files}

def finish_job(job,status,error=None):
    with db.tx() as con:
        current=con.execute('SELECT cancel_requested FROM jobs WHERE id=?',(job['id'],)).fetchone()
        if status=='succeeded' and current['cancel_requested']: status='cancelled'
        con.execute('UPDATE jobs SET status=?,error=?,updated_at=? WHERE id=?',(status,error,db.now(),job['id']))
        if job['type']=='prepare':
            con.execute('UPDATE images SET status=?,error=? WHERE id=?',('ready' if status=='succeeded' else status,error,job['image_id']))


def recover_interrupted(kinds):
    with db.tx() as con:
        con.execute("UPDATE jobs SET status='failed',error='工作进程中断，可点击重试',updated_at=? WHERE status='running' AND type IN (?,?)",(db.now(),*kinds))
        if 'prepare' in kinds:
            con.execute("""UPDATE images SET status=(SELECT status FROM jobs WHERE image_id=images.id AND type='prepare'),
              error=(SELECT error FROM jobs WHERE image_id=images.id AND type='prepare') WHERE status='preparing'
              AND EXISTS(SELECT 1 FROM jobs WHERE image_id=images.id AND type='prepare' AND status IN ('failed','cancelled'))""")


def run_job(job):
    with (DATA/'logs'/(job['id']+'.log')).open('ab',buffering=0) as log:
        try:
            HANDLERS[job['type']](job,log)
            check_cancel(job['id'])
            finish_job(job,'succeeded')
        except Cancelled:
            finish_job(job,'cancelled')
        except Exception as e:
            log.write(traceback.format_exc().encode())
            finish_job(job,'failed',str(e)[:2000])

def main():
    parser=argparse.ArgumentParser();parser.add_argument('lane',choices=('cpu','gpu'));parser.add_argument('--once',action='store_true');args=parser.parse_args()
    db.init();lock=open(DATA/'run'/(args.lane+'.lock'),'a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    kinds=('prepare','export') if args.lane=='cpu' else ('proposal','filter')
    recover_interrupted(kinds)
    while True:
        with db.tx() as con:
            row=con.execute("SELECT * FROM jobs WHERE status='queued' AND type IN (?,?) ORDER BY created_at,id LIMIT 1",kinds).fetchone()
            if row:con.execute("UPDATE jobs SET status='running',error=NULL,updated_at=? WHERE id=?",(db.now(),row['id']))
        if row:run_job(db.job_view(dict(row)))
        elif args.once:return
        else:time.sleep(1)
        if args.once:return

if __name__=='__main__':main()
