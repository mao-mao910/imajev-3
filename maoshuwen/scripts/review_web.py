#!/usr/bin/env python3
import argparse,json,os,threading
from pathlib import Path
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
from urllib.parse import urlparse
p=argparse.ArgumentParser();p.add_argument('--review',required=True);p.add_argument('--port',type=int,default=8765);a=p.parse_args();folder=Path(a.review).resolve()
rows={r['id']:r for r in map(json.loads,(folder/'candidates.jsonl').read_text().splitlines())};lock=threading.Lock();statefile=folder/'review_labels.json'
state=json.loads(statefile.read_text()) if statefile.exists() else {i:'no' for i in (folder/'confirmed_no.txt').read_text().split() if i in rows}
def atomic(path,s):
 t=path.with_suffix(path.suffix+'.tmp');t.write_text(s,encoding='utf-8');os.replace(t,path)
def save():
 atomic(statefile,json.dumps(state,ensure_ascii=False,indent=2))
 for label,name in [('no','confirmed_no'),('yes','confirmed_present'),('uncertain','uncertain')]:
  ids=[i for i in rows if state.get(i)==label];atomic(folder/(name+'.txt'),''.join(i+'\n' for i in ids));atomic(folder/(name+'.jsonl'),''.join(json.dumps(dict(rows[i],review_label=label),ensure_ascii=False)+'\n' for i in ids))
save()
HTML='''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>EM 候选框审核</title><style>body{font:16px system-ui;background:#17191c;color:#eee;margin:20px}header{position:sticky;top:0;background:#17191c;padding:12px;z-index:2}button,select{padding:9px;margin:3px;cursor:pointer}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:12px}article{background:#282b30;padding:10px;border:3px solid #555;border-radius:8px}article[data-label=yes]{border-color:#e6a33b}article[data-label=no]{border-color:#39b980}article[data-label=uncertain]{border-color:#8d9cbd}img{width:100%;height:250px;object-fit:contain;cursor:zoom-in}button.active{outline:3px solid white;background:#456}dialog{background:#222;color:white;max-width:95vw;max-height:95vh}dialog img{width:auto;height:auto;max-width:88vw;max-height:80vh}</style><header><h2>EM 候选框审核</h2><div id="stats"></div><select id="filter"><option value="pending">待审核</option><option value="all">全部</option><option value="yes">有</option><option value="no">没有</option><option value="uncertain">不确定</option></select><button id="prev">上一页</button><span id="page"></span><button id="next">下一页</button><button id="refresh">刷新列表</button><span id="status"></span></header><main></main><dialog><button onclick="this.parentNode.close()">关闭</button><br><img></dialog><script>
let data,ids=[],page=0;const size=24,$=s=>document.querySelector(s);const labels={yes:'有',no:'没有',uncertain:'不确定',pending:'撤销'};function stats(){let c={yes:0,no:0,uncertain:0,pending:0};for(let i of data.ids)c[data.labels[i]||'pending']++;$('#stats').textContent=`总数 ${data.ids.length} | 有 ${c.yes} | 没有 ${c.no} | 不确定 ${c.uncertain} | 待审 ${c.pending}`}
function list(){let f=$('#filter').value;ids=data.ids.filter(i=>f==='all'||(data.labels[i]||'pending')===f);page=0;render()}
function paint(el,i){el.dataset.label=data.labels[i]||'pending';for(let b of el.querySelectorAll('button'))b.classList.toggle('active',b.dataset.label===el.dataset.label)}
function render(){let m=$('main');m.replaceChildren();$('#page').textContent=`${page+1} / ${Math.max(1,Math.ceil(ids.length/size))}`;for(let i of ids.slice(page*size,(page+1)*size)){let el=document.createElement('article'),img=document.createElement('img');img.src='/image/'+encodeURIComponent(i);img.loading='lazy';img.onclick=()=>{$('dialog img').src=img.src;$('dialog').showModal()};el.append(img,document.createTextNode(i),document.createElement('br'));for(let [v,t] of Object.entries(labels)){let b=document.createElement('button');b.textContent=t;b.dataset.label=v;b.onclick=async()=>{let buttons=el.querySelectorAll('button');buttons.forEach(x=>x.disabled=true);try{let r=await fetch('/label',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({id:i,label:v})});if(!r.ok)throw Error(await r.text());data.labels[i]=v;paint(el,i);stats();$('#status').textContent='已保存 '+i}catch(e){$('#status').textContent='保存失败 '+e}finally{buttons.forEach(x=>x.disabled=false)}};el.append(b)}paint(el,i);m.append(el)}stats()}
$('#filter').onchange=list;$('#refresh').onclick=list;$('#prev').onclick=()=>{if(page>0){page--;render()}};$('#next').onclick=()=>{if((page+1)*size<ids.length){page++;render()}};fetch('/data').then(r=>r.json()).then(d=>{data=d;list()});</script></html>'''
class Handler(BaseHTTPRequestHandler):
 def send(self,body,typ='text/plain; charset=utf-8',code=200):
  if isinstance(body,str):body=body.encode()
  self.send_response(code);self.send_header('Content-Type',typ);self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(body)
 def do_GET(self):
  path=urlparse(self.path).path
  if path=='/':return self.send(HTML,'text/html; charset=utf-8')
  if path=='/data':
   with lock:return self.send(json.dumps({'ids':list(rows),'labels':state}),'application/json')
  if path.startswith('/image/'):
   i=path.split('/')[-1]
   if i in rows:
    f=folder/'boxed'/f'{i}.png'
    if f.is_file():return self.send(f.read_bytes(),'image/png')
  self.send('Not found',code=404)
 def do_POST(self):
  try:
   if self.path!='/label':raise ValueError('bad path')
   n=int(self.headers['Content-Length']);assert 0<n<4096
   d=json.loads(self.rfile.read(n));i=d['id'];v=d['label'];assert i in rows and v in ('yes','no','uncertain','pending')
   with lock:
    if v=='pending':state.pop(i,None)
    else:state[i]=v
    save()
   self.send('OK')
  except Exception as e:self.send(str(e),code=400)
print(f'Open http://127.0.0.1:{a.port} | {len(rows)} candidates',flush=True);ThreadingHTTPServer(('127.0.0.1',a.port),Handler).serve_forever()
