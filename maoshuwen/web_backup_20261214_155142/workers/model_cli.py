"""JSON-line IPC only. Runs inside the model's existing Python environment.

This subprocess never opens the SQLite database. The parent uses the newer
Web environment SQLite library and commits each completed inference unit.
"""
import argparse
import ctypes
import json
import os
import signal
import sys
import numpy as np
from backend.imaging import open_gray,crop
from .models import create

def reply(obj): print('@@'+json.dumps(obj,separators=(',',':'),allow_nan=False),flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('kind');parser.add_argument('--device',default='cuda:1')
    parser.add_argument('--params',default='{}')
    args=parser.parse_args()
    # Terminate an inference child if its owning worker dies (Linux deployment).
    parent=os.getppid()
    ctypes.CDLL(None).prctl(1,signal.SIGTERM)
    if os.getppid()!=parent: return
    model=create(args.kind,args.device,json.loads(args.params))
    reply({'ready':True})
    current=None;gray=None
    try:
        for line in sys.stdin:
            request=json.loads(line)
            if current!=request['path']:
                gray=open_gray(request['path']);current=request['path']
            t=request['tile']
            if args.kind in ('sam','pfrpn'):
                patch=np.ascontiguousarray(gray[t['y']:t['y']+t['h'],t['x']:t['x']+t['w']])
                boxes=[{k:float(b[k]) for k in ('x','y','w','h','score')} for b in model.run(patch)]
                reply({'boxes':boxes})
            elif args.kind=='jev' and 'boxes' in request:
                patches=[crop(gray,box,t)[0] for box in request['boxes']]
                reply({'answers':model.predict_batch(patches)})
            else:
                patch,_=crop(gray,request['box'],t)
                reply(model.predict(patch))
    finally: model.close()

if __name__=='__main__': main()
