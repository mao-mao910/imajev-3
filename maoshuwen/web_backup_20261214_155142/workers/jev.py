"""Direct imajev inference. No web server, HTTP client, graphs, or serving lifecycle.

Scoring recipe extracted from imajev/scripts/playground/server.py TorchBackend:
one presentation, unmerged PEFT adapter, trained readout, shipped calibration.
The existing torch_decision and vision_decision modules are read-only dependencies.
"""
import gc
import json
import sys
from PIL import Image
from backend.config import JEV_ROOT

STATE={'image':'Grayscale electron microscopy (EM) image of tissue. The region to judge is the centre of the image; the margin around it is surrounding tissue.'}
QUESTION={'type':'choice','instructions':'Is there an object in the centre of the image?', 'criteria':{
    'yes':'The centre contains one distinct structure with a closed boundary; its outline or membrane can be told apart from the surroundings.',
    'no':'Only uniform background, noise or sectioning artefacts; there is no closed outline.',
    'unsure':'There is a suspicious structure, but its boundary cannot be confirmed.'}}

class JevFilter:
    def __init__(self,device,max_side=1536):
        self.max_side=max_side
        sys.path[:0]=[str(JEV_ROOT/'src'),str(JEV_ROOT/'scripts')]
        import torch
        from peft import PeftModel
        from torch_decision import TorchDecision
        from vision_decision.calibration import TemperatureCalibrator
        from vision_decision.jev_api import to_request
        from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
        print('JEV 推理内核：'+('FLA + causal-conv1d' if qwen.is_fast_path_available else 'PyTorch 回退'),file=sys.stderr,flush=True)
        bundle=json.loads((JEV_ROOT/'artifacts/model-qwen4b.json').read_text())
        adapter=JEV_ROOT/'adapters/imajev-4b'
        self.engine=TorchDecision(bundle['path'],device,dtype=torch.bfloat16,max_length=4096)
        self.engine.model=PeftModel.from_pretrained(self.engine.model,str(adapter)).eval()
        # Each crop is a single forward pass, with no token generation to cache.
        self.engine.model.get_base_model().model.language_model.config.use_cache=False
        self.engine.enable_readout(adapter,trainable=False)
        self.calibration=TemperatureCalibrator.load(adapter/'calibration.json')
        self.request=to_request({'state':STATE,'questions':{'present':QUESTION}})
        from vision_decision.scoring import compile_question,verified_label_ids
        self.field=self.request.fields[0]
        header,self.choices,texts=compile_question(self.field,self.request.state,self.engine.prompt_layout)
        labels=self.engine.labels(len(self.choices),1)
        prompt=header+'\n'.join(f'{label}: {text}' for label,text in zip(labels,texts))
        self.rendered=self.engine.render(prompt,1)
        self.token_ids=verified_label_ids(self.engine.processor.tokenizer,self.rendered,labels)
        self.batch_limit=None
        self.single_rechecks=0

    def predict(self,crop):
        return self.predict_batch([crop])[0]

    def predict_batch(self,crops):
        """Keep one image per example; return calibrated results in input order."""
        import torch
        if not crops:return []
        if self.batch_limit and len(crops)>self.batch_limit:
            limit=self.batch_limit
            return [answer for start in range(0,len(crops),limit)
                    for answer in self.predict_batch(crops[start:start+limit])]
        try:
            return self._predict_batch(crops)
        except torch.cuda.OutOfMemoryError:
            if len(crops)==1:raise
        # Leave the exception scope to release failed-forward tensors before retrying.
        gc.collect();torch.cuda.empty_cache()
        self.batch_limit=max(1,len(crops)//2)
        print(f'JEV 显存不足，每批降至 {self.batch_limit} 框',file=sys.stderr,flush=True)
        return self.predict_batch(crops)

    def _predict_batch(self,crops):
        import torch
        from vision_decision.scoring import result_from_logits
        from vision_decision.jev_api import to_response
        examples=[]
        for crop in crops:
            image=Image.fromarray(crop).convert('RGB')
            image.thumbnail((self.max_side,self.max_side),Image.Resampling.LANCZOS)
            examples.append((self.rendered,[image],self.token_ids,None))
        with torch.inference_mode():
            inputs,ids,_=self.engine.collate(examples)
            logits=torch.stack(self.engine.candidate_logits_batch(inputs,ids)).float().cpu().tolist()
        answers=[]
        for index,values in enumerate(logits):
            result=result_from_logits(self.choices,values,token_ids=self.token_ids)
            result=self.calibration.calibrate_result(result,self.field.type,len(result.scores)-1,image=True,photo_only=False)
            # BF16 batching can flip very close choices; recheck those at batch size 1.
            top=sorted(result.scores.values(),reverse=True)
            if len(crops)>1 and top[0]-top[1]<.05:
                self.single_rechecks+=1
                answers.append(self.predict(crops[index]))
                continue
            answer=to_response(self.request,[result],model='imajev-4b')['answers']['present']
            answers.append({'decision':'abstained' if answer['abstained'] else answer['choice'],
                            'p_yes':answer['probabilities']['yes'],'keep':answer['choice']=='yes' and not answer['abstained']})
        return answers

    def close(self):
        import torch
        del self.engine
        gc.collect();torch.cuda.empty_cache()
