"""Minimal model factories: instantiated once per stage, released on exit."""
import sys
from backend.config import EM_ROOT,CHECKPOINTS

def create(kind,device,params=None):
    params=params or {}
    sys.path.insert(0,str(EM_ROOT/'code'))
    if kind=='sam':
        from emprop.proposals.g3_sam2_amg import Sam2AmgRunner
        return Sam2AmgRunner(str(CHECKPOINTS/'sam2.1/sam2.1_hiera_large.pt'),device=device,
                            points_per_batch=params.get('sam_points_per_batch',64),
                            pred_iou_thresh=params.get('sam_pred_iou_thresh',.88),
                            stability_score_thresh=params.get('sam_stability_score_thresh',.95),
                            min_mask_region_area=params.get('sam_min_mask_region_area',16))
    if kind=='pfrpn':
        from emprop.proposals.g7_pfrpn import PfrpnRunner
        return PfrpnRunner(config=str(EM_ROOT/'third_party/PF-RPN/configs/pf-rpn/pf-rpn_coco-imagenet.py'),
                           checkpoint=str(EM_ROOT/'third_party/pfrpn_checkpoints/pf_rpn_swinb_5p_coco_imagenet.pth'),device=device,
                           score_thr=params.get('pfrpn_score_thr',.05),max_per_img=params.get('pfrpn_max_per_img',900),
                           stretch=params.get('pfrpn_stretch',True))
    if kind=='jev':
        from .jev import JevFilter
        return JevFilter(device,max_side=params.get('jev_max_side',1536))
    if kind=='vlm': return VlmFilter(device)
    raise ValueError(kind)

class VlmFilter:
    def __init__(self,device):
        from emprop.vlm.qwen3vl import Qwen3VLObjectness
        self.model=Qwen3VLObjectness(str(CHECKPOINTS/'Qwen3-VL-4B-Instruct'),device=device)

    def predict(self,crop):
        import torch
        from PIL import Image
        m=self.model
        messages=[{'role':'user','content':[{'type':'image'},{'type':'text','text':m.prompt}]}]
        text=m.proc.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        inputs=m.proc(text=[text],images=[Image.fromarray(crop).convert('RGB')],return_tensors='pt').to(m.model.device)
        with torch.inference_mode():
            logits=m.model(**inputs).logits[0,-1,m.allowed].float()
            probs=torch.softmax(logits,dim=-1).cpu().tolist()
        return {'decision':m.allowed_str[m.allowed[max(range(len(probs)),key=probs.__getitem__)]],
                'p_yes':sum(p for i,p in enumerate(probs) if m.allowed_str[m.allowed[i]]=='yes')}

    def close(self):
        import gc,torch
        del self.model
        gc.collect();torch.cuda.empty_cache()
