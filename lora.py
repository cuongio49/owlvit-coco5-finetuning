"""Explicit low-rank residual for OWL-ViT; no PEFT wrapper or quantization."""
import math
import torch
from torch import nn

class LoRALinear(nn.Module):
    def __init__(self, base, rank=8, alpha=16, dropout=.05):
        super().__init__()
        if not isinstance(base, nn.Linear) or not 0 < rank <= min(base.in_features,base.out_features):
            raise ValueError('Invalid LoRA target/rank')
        self.base=base
        self.base.requires_grad_(False)
        self.A=nn.Parameter(base.weight.new_empty(rank,base.in_features))
        self.B=nn.Parameter(base.weight.new_zeros(base.out_features,rank))
        nn.init.kaiming_uniform_(self.A,a=math.sqrt(5))
        self.dropout=nn.Dropout(dropout)
        self.scale=alpha/rank
        self._owl_lora=True
    def forward(self,x):
        return self.base(x)+self.scale*torch.nn.functional.linear(torch.nn.functional.linear(self.dropout(x),self.A),self.B)

def inject(model, rank=8, alpha=16, dropout=.05, blocks=4):
    model.requires_grad_(False)
    layers=model.owlvit.vision_model.encoder.layers
    assert len(layers)==12, 'Unexpected Vision Encoder structure'
    assert 1<=blocks<=12
    targets=[]
    for i in range(len(layers)-blocks,len(layers)):
        attn=layers[i].self_attn
        for name in ('q_proj','v_proj'):
            linear=getattr(attn,name)
            assert isinstance(linear,nn.Linear) and linear.in_features==linear.out_features==768
            setattr(attn,name,LoRALinear(linear,rank,alpha,dropout))
            targets.append(f'owlvit.vision_model.encoder.layers.{i}.self_attn.{name}')
    model.class_head.requires_grad_(True)
    model.box_head.requires_grad_(True)
    names={n for n,p in model.named_parameters() if p.requires_grad}
    lora_names={f'{t}.{suffix}' for t in targets for suffix in ('A','B')}
    head_names={n for n in names if n.startswith(('class_head.','box_head.'))}
    assert names==lora_names|head_names
    n_lora=sum(p.numel() for n,p in model.named_parameters() if n in lora_names)
    n_head=sum(p.numel() for n,p in model.named_parameters() if n in head_names)
    assert n_lora==2*blocks*rank*1536 and n_head==1579526,(n_lora,n_head)
    assert sum(p.numel() for p in model.parameters())==153231879+n_lora
    return targets, names

def selected_state(model):
    return {n:p.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}

def load_selected(model, state):
    params={n:p for n,p in model.named_parameters() if p.requires_grad}
    if set(params)!=set(state): raise ValueError('Checkpoint trainable keys differ from model')
    with torch.no_grad():
        for n,p in params.items():
            x=state[n]
            if x.shape!=p.shape or x.dtype!=p.dtype or not torch.isfinite(x).all():
                raise ValueError(f'Invalid checkpoint tensor: {n}')
            p.copy_(x)

def selftest():
    torch.manual_seed(42)
    layer=nn.Linear(8,8)
    x=torch.randn(2,8)
    reference=layer(x).detach().clone()
    module=LoRALinear(layer,rank=2,alpha=4,dropout=.05)
    assert torch.equal(reference,module(x))
    opt=torch.optim.AdamW([module.A,module.B],lr=.01)
    module(x).square().sum().backward()
    assert module.B.grad.abs().sum()>0 and module.A.grad.abs().sum()==0
    assert layer.weight.grad is None and layer.bias.grad is None
    opt.step(); assert not torch.equal(reference,module(x))
    snap=selected_state(module); opt_state=opt.state_dict()
    fresh=LoRALinear(nn.Linear(8,8),2,4,.05)
    fresh.base.load_state_dict(layer.state_dict())
    load_selected(fresh,snap)
    opt2=torch.optim.AdamW([fresh.A,fresh.B],lr=.01);opt2.load_state_dict(opt_state)
    module.eval();fresh.eval();assert torch.equal(module(x),fresh(x))
    print('PASS: LoRA zero-init, gradients, frozen base, adapter and optimizer roundtrip')