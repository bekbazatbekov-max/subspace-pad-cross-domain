"""Hyperparameter selection for PCA-TP family on a dev split, separately per dataset.
Grid: d (PCA dim), q (subspace dim), W step lr (0 = no W) and margin alpha.
Criterion: dev EER; ties (common when dev EER saturates at 0) broken by higher dev AUC, then by the simpler model."""
import numpy as np, itertools, time
from pcatp import PCATP, Affine, eer_threshold
from baselines import Base
from sklearn.metrics import roc_auc_score
GRID_D=[50,100,200]; GRID_Q=[5,10,20,40]; GRID_W=[(0,0),(0.002,0.05),(0.002,0.2),(0.01,0.05),(0.01,0.2),(0.05,0.05),(0.05,0.2)]
def dev_score(m, Xtr, ytr, Xdv, ydv):
    m.fit(Xtr,ytr); s=m.score(Xdv); _,eer=eer_threshold(s,ydv==0); return eer, roc_auc_score(ydv==0,s)
def key(eer,auc,cx): return (round(eer,6), -round(auc,6), cx)
def select(family, Xtr, ytr, Xdv, ydv, iters=3000, seeds=(0,)):
    """family in {'PCA','Affine'}; returns best dict(d,q,lr,alpha) and the full log."""
    Cls = Affine if family=='Affine' else PCATP
    log=[]; best=None
    # stage 1: d,q without W (fast)
    for d,q in itertools.product(GRID_D,GRID_Q):
        eer,auc=dev_score(Cls(d=d,q=q,use_W=False),Xtr,ytr,Xdv,ydv); k=key(eer,auc,(d,q,0)); log.append(dict(d=d,q=q,lr=0,alpha=0,eer=eer,auc=auc))
        if best is None or k<best[0]: best=(k,dict(d=d,q=q,lr=0,alpha=0))
    d0,q0=best[1]['d'],best[1]['q']
    # stage 2: W step and margin at the chosen d,q (averaged over seeds)
    for lr,al in GRID_W[1:]:
        r=[dev_score(Cls(d=d0,q=q0,use_W=True,iters=iters,lr=lr,alpha=al,seed=s),Xtr,ytr,Xdv,ydv) for s in seeds]
        eer=float(np.mean([x[0] for x in r])); auc=float(np.mean([x[1] for x in r])); k=key(eer,auc,(d0,q0,1)); log.append(dict(d=d0,q=q0,lr=lr,alpha=al,eer=eer,auc=auc))
        if k<best[0]: best=(k,dict(d=d0,q=q0,lr=lr,alpha=al))
    return best[1], log
def make(family, hp, iters=3000, seed=0, mode='two'):
    Cls = Affine if family=='Affine' else PCATP
    return Cls(d=hp['d'],q=hp['q'],use_W=hp['lr']>0,iters=iters,lr=hp['lr'] or 0.01,alpha=hp['alpha'] or 0.1,seed=seed,mode=mode)
def select_base(kind, Xtr,ytr,Xdv,ydv):
    best=None
    for d in GRID_D:
        for C in ([0.1,1,10] if kind in('svm','logreg') else [None]):
            m=Base(kind,d,**({'C':C} if C else {})); eer,auc=dev_score(m,Xtr,ytr,Xdv,ydv); k=key(eer,auc,(d,C or 0))
            if best is None or k<best[0]: best=(k,dict(d=d,C=C))
    return best[1]
