"""Local-only inference API for the OWL-ViT research demo."""
from pathlib import Path
import hashlib, io, os, time, threading, json
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
MODEL_ID = 'google/owlvit-base-patch32'
REVISION = 'cbc355fb364588351c5d51c7f74465e8e7ec6f72'
REGISTRY = json.loads((ROOT / 'model_registry.json').read_text(encoding='utf-8'))
CODES = ['Z0','H1','H2','L2','L3','H1_NEG','H2_NEG','H1_R50','H2_R50']
app = FastAPI(title='OWL-ViT Lab', docs_url=None, redoc_url=None)
LOCK = threading.Lock()
CACHE = None
Image.MAX_IMAGE_PIXELS = 25_000_000

@app.get('/')
def home():
    return FileResponse(ROOT / 'index.html', media_type='text/html')

def checkpoint_dir(code):
    p = ROOT / 'checkpoints' / code
    anchor = 'adapter_heads.pt' if REGISTRY[code]['type'] == 'lora' else 'model.safetensors'
    return p if (p / anchor).is_file() else p / 'best_model' if (p / 'best_model' / anchor).is_file() else p


def model_status(code):
    if code == 'Z0':
        return {'code':code,'available':True,'type':'pretrained','message':'Cần tải hoặc có cache mô hình nền đúng revision.'}
    entry=REGISTRY[code]; p=checkpoint_dir(code)
    required=list(entry['hashes'])
    if entry['type']=='lora':
        required += ['base.json','config.json','processor/preprocessor_config.json','processor/tokenizer_config.json','processor/vocab.json','processor/merges.txt']
    missing=[f for f in required if not (p/f).is_file()]
    return {'code':code,'available':not missing,'type':entry['type'],'epoch':entry['epoch'],
            'message':('Đã tìm thấy tệp; kiểm tra SHA-256 khi nạp.' if not missing else 'Thiếu: '+', '.join(missing)),
            'directory':str(p.relative_to(ROOT))}


@app.get('/api/status')
def status():
    try:
        import torch
        import transformers
        return {'device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU', 'models':[model_status(c) for c in CODES], 'revision':REVISION}
    except ImportError as e:
        raise HTTPException(503, 'Chưa cài đủ torch và transformers. Chạy install.bat.') from e


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def verify_checkpoint(code, p):
    st=model_status(code)
    if not st['available']: raise RuntimeError(st['message']+' — '+st['directory'])
    for name,expected in REGISTRY[code]['hashes'].items():
        if digest(p/name)!=expected:
            raise RuntimeError(f'{code}: SHA-256 không khớp nhật ký khóa Test: {name}. Hãy sử dụng best_model gốc, đúng cấu hình.')


def load_model(code):
    global CACHE
    import torch
    from transformers import OwlViTForObjectDetection, OwlViTProcessor
    from lora import inject, load_selected
    if CACHE and CACHE[0] == code:
        return CACHE[1:]
    CACHE = None
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if code != 'Z0':
        p=checkpoint_dir(code)
        verify_checkpoint(code,p)
    if code!='Z0' and REGISTRY[code]['type']=='full':
        model,info=OwlViTForObjectDetection.from_pretrained(str(p),local_files_only=True,use_safetensors=True,output_loading_info=True)
        if any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):
            raise RuntimeError('Checkpoint đầy đủ không khớp kiến trúc OWL-ViT.')
        processor=OwlViTProcessor.from_pretrained(str(p),local_files_only=True)
    else:
        model=OwlViTForObjectDetection.from_pretrained(MODEL_ID,revision=REVISION)
        if code=='Z0':
            processor=OwlViTProcessor.from_pretrained(MODEL_ID,revision=REVISION)
        else:
            base=json.loads((p/'base.json').read_text(encoding='utf-8'))
            cfg=json.loads((p/'config.json').read_text(encoding='utf-8'))
            if base.get('model')!=MODEL_ID or base.get('revision')!=REVISION:
                raise RuntimeError('Mô hình nền hoặc revision không khớp.')
            expected={'lora_rank':8,'lora_alpha':16,'lora_dropout':.05,'lora_blocks':4,'lora_targets':'Vision Q/V','variant':code}
            if any(cfg.get(k)!=v for k,v in expected.items()): raise RuntimeError('Cấu hình adapter không khớp thực nghiệm.')
            inject(model,rank=8,alpha=16,dropout=.05,blocks=4)
            state=torch.load(p/'adapter_heads.pt',map_location='cpu',weights_only=True)
            if state.get('epoch')!=REGISTRY[code]['epoch']: raise RuntimeError('Sai epoch checkpoint.')
            load_selected(model,state['heads'])
            processor=OwlViTProcessor.from_pretrained(str(p/'processor'),local_files_only=True)
    model.requires_grad_(False).eval().to(device)
    CACHE=(code,model,processor,device)
    return CACHE[1:]


def iou(a,b):
    ax,ay,aw,ah=a; bx,by,bw,bh=b
    overlap=max(0,min(ax+aw,bx+bw)-max(ax,bx))*max(0,min(ay+ah,by+bh)-max(ay,by))
    return overlap/max(1e-9,aw*ah+bw*bh-overlap)


def classwise_nms(records, threshold, max_boxes=100):
    kept=[]
    for k in sorted({p['query_index'] for p in records}):
        rs=sorted((p for p in records if p['query_index']==k),key=lambda p:-p['score'])
        while rs:
            cur=rs.pop(0); kept.append(cur)
            rs=[p for p in rs if iou(cur['bbox'],p['bbox'])<=threshold]
    return sorted(kept,key=lambda p:-p['score'])[:max_boxes]

@app.post('/api/detect')
def detect(image: UploadFile=File(...), model: str=Form('Z0'), queries: str=Form(...), confidence: float=Form(.25), nms: float=Form(.5)):
    if model not in CODES: raise HTTPException(400,'Mã mô hình không hợp lệ.')
    st=model_status(model)
    if not st['available']: raise HTTPException(409,st['message']+' — '+st['directory'])
    if not .05 <= confidence <= .95 or not .1 <= nms <= .9: raise HTTPException(400,'Ngưỡng không hợp lệ.')
    names=list(dict.fromkeys(x.strip() for x in queries.split(',') if x.strip()))
    if not 1<=len(names)<=12 or any(len(x)>100 for x in names): raise HTTPException(400,'Nhập 1–12 truy vấn, mỗi truy vấn không quá 100 ký tự.')
    if image.content_type not in ('image/jpeg','image/png','image/webp'): raise HTTPException(400,'Chỉ hỗ trợ JPG, PNG hoặc WEBP.')
    raw=image.file.read(15*1024*1024+1)
    if len(raw)>15*1024*1024: raise HTTPException(413,'Ảnh vượt quá 15 MB.')
    try:
        with Image.open(io.BytesIO(raw)) as im:
            if im.width*im.height>25_000_000: raise ValueError('Ảnh quá lớn')
            im=ImageOps.exif_transpose(im).convert('RGB')
    except Exception as e: raise HTTPException(400,'Không đọc được ảnh hoặc ảnh quá lớn.') from e
    try:
        import torch
        with LOCK:
            net,processor,device=load_model(model)
            t0=time.perf_counter()
            prompts=[x if x.lower().startswith('a photo of ') else 'a photo of a '+x for x in names]
            batch=processor(text=[prompts],images=[im],return_tensors='pt').to(device)
            if device.type=='cuda': torch.cuda.synchronize()
            start=time.perf_counter()
            with torch.inference_mode(): result=net(**batch)
            if device.type=='cuda': torch.cuda.synchronize()
            forward=(time.perf_counter()-start)*1000
            items=processor.image_processor.post_process_object_detection(result,threshold=confidence,target_sizes=torch.tensor([[im.height,im.width]],device=device))[0]
            records=[]
            for s,k,b in zip(items['scores'].cpu().tolist(),items['labels'].cpu().tolist(),items['boxes'].cpu().tolist()):
                if not 0<=k<len(names): continue
                x1,y1,x2,y2=b
                x1=max(0,min(x1,im.width)); x2=max(0,min(x2,im.width)); y1=max(0,min(y1,im.height)); y2=max(0,min(y2,im.height))
                if x2>x1 and y2>y1: records.append({'label':names[k],'query_index':k,'score':s,'bbox':[x1,y1,x2-x1,y2-y1]})
            records=classwise_nms(records,nms)
            return {'mode':'live','model':model,'revision':REVISION,'width':im.width,'height':im.height,'queries':names,'prompts':prompts,'confidence':confidence,'nms':nms,'predictions':records,'forward_ms':forward,'total_ms':(time.perf_counter()-t0)*1000,'device':str(device),'note':'Timing excludes initial model loading. Not a benchmark.'}
    except Exception as e:
        raise HTTPException(503,f'Suy luận không thành công ({type(e).__name__}): {str(e)[:450]}') from e

if __name__=='__main__':
    import uvicorn
    uvicorn.run(app,host='127.0.0.1',port=8000)
