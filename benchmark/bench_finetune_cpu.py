"""CPU time of one fine-tuning iteration (ResNet-18, batch 32) for full, last-block and BN+fc fine-tuning, and CPU inference of ViT backbones.
Usage: python bench_finetune_cpu.py THREADS"""
import torch,torchvision,time,torch.nn as nn,sys,numpy as np,timm
th=int(sys.argv[1]); torch.set_num_threads(th)
def make():
    m=torchvision.models.resnet18(); m.fc=nn.Linear(512,1); return m
def step_time(mode, n=12):
    m=make()
    for p in m.parameters(): p.requires_grad=False
    mods={'full':[m],'last_block':[m.layer4,m.fc],'bn_fc':[x for x in m.modules() if isinstance(x,nn.BatchNorm2d)]+[m.fc]}[mode]
    ps=[p for mm in mods for p in mm.parameters()]
    for p in ps: p.requires_grad=True
    opt=torch.optim.Adam(ps,3e-5); x=torch.rand(32,3,224,224); y=torch.rand(32); ts=[]
    m.train() if mode=='full' else m.eval()
    if mode=='last_block': m.layer4.train()
    for i in range(n):
        a=time.perf_counter(); l=nn.functional.binary_cross_entropy_with_logits(m(x).view(-1),y); opt.zero_grad(); l.backward(); opt.step(); ts.append(time.perf_counter()-a)
    return np.median(ts[2:])
for mode in ['full','last_block','bn_fc']:
    t=step_time(mode); print(f'threads {th} {mode:11s} step {t:.2f} s -> 300 it {300*t/60:.1f} min', flush=True)
with torch.no_grad():
    for name,kw in [('vit_small_patch14_dinov2.lvd142m',dict(img_size=224)),('vit_base_patch16_clip_224.openai',{})]:
        m=timm.create_model(name,pretrained=False,num_classes=0,**kw).eval(); x=torch.rand(1,3,224,224)
        for _ in range(3): m(x)
        ts=[]
        for _ in range(15):
            a=time.perf_counter(); m(x); ts.append(time.perf_counter()-a)
        print(f'threads {th} {name} inference {1000*np.median(ts):.1f} ms, params {sum(p.numel() for p in m.parameters())/1e6:.1f}M', flush=True)
