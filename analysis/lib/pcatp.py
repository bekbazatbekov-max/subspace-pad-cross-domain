import numpy as np, time
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, roc_curve
def l2n(X): return X/ (np.linalg.norm(X,axis=1,keepdims=True)+1e-12)
class PCATP:
    """PCA -> linear triplet embedding W (dot-product similarity) -> projection onto class subspaces.
    y: 0 = live, 1..K = attack types."""
    def __init__(self, d=100, r=None, q=10, iters=20000, alpha=0.1, lr=0.01, wd=1e-5, batch=32, use_W=True, mode='two', seed=0):
        self.__dict__.update(dict(d=d,r=r,q=q,iters=iters,alpha=alpha,lr=lr,wd=wd,batch=batch,use_W=use_W,mode=mode,seed=seed))
    def _prep(self, X): return l2n(self.pca.transform(X))
    def fit(self, X, y):
        rng=np.random.default_rng(self.seed); t0=time.time()
        d=min(self.d, X.shape[0]-1, X.shape[1]); self.pca=PCA(n_components=d, random_state=self.seed).fit(X)
        Z=self._prep(X); r=self.r or d
        self.W=np.eye(r,d)
        if self.use_W: self._train_W(Z,y,rng,self.iters)
        self.Zfit, self.yfit = Z, y
        self._build(Z,y); self.fit_time=time.time()-t0; return self
    def _train_W(self, Z, y, rng, iters):
        cls=np.unique(y); idx={c:np.where(y==c)[0] for c in cls}; W=self.W; B=self.batch
        for it in range(iters):
            # anchor class: half live, half attack types (balanced)
            ca = rng.choice(cls, B)
            a_i=np.array([rng.choice(idx[c]) for c in ca]); p_i=np.array([rng.choice(idx[c]) for c in ca])
            # negatives: for live anchors -> any attack; for attack anchors -> live
            cn=np.where(ca==0, rng.choice(cls[cls!=0], B) if len(cls)>1 else 0, 0)
            n_i=np.array([rng.choice(idx[c]) for c in cn])
            a,p,n=Z[a_i],Z[p_i],Z[n_i]
            Wa,Wp,Wn=a@W.T,p@W.T,n@W.T
            viol=self.alpha+(Wa*Wn).sum(1)-(Wa*Wp).sum(1)>0
            if viol.any():
                a_,dn=a[viol],(n-p)[viol]
                G=W@(a_.T@dn + dn.T@a_)/B
                W=W-self.lr*G
            W=W-self.wd*W
        self.W=W
    def _basis(self, Zc):
        U,S,Vt=np.linalg.svd(Zc, full_matrices=False)
        q=min(self.q, Vt.shape[0]); return Vt[:q].T  # r x q
    def _build(self, Z, y):
        E=l2n(Z@self.W.T); self.Q={c:self._basis(E[y==c]) for c in np.unique(y)}
    def add_class(self, X, label, retrain_iters=0):
        Z=self._prep(X)
        if retrain_iters>0:
            Zall=np.vstack([self.Zfit,Z]); yall=np.concatenate([self.yfit,np.full(len(Z),label)])
            self._train_W(Zall,yall,np.random.default_rng(self.seed+1),retrain_iters)
            self._build(Zall,yall)
        else:
            E=l2n(Z@self.W.T); self.Q[label]=self._basis(E)
        return self
    def score(self, X):  # higher = more live
        E=l2n(self._prep(X)@self.W.T)
        live=((E@self.Q[0])**2).sum(1)
        if self.mode=='one': return live
        att=np.max(np.stack([((E@Q)**2).sum(1) for c,Q in self.Q.items() if c!=0]),0)
        return live-att
def eer_threshold(scores, live):
    fpr,tpr,thr=roc_curve(live,scores); fnr=1-tpr; i=np.nanargmin(np.abs(fnr-fpr)); return thr[i], (fpr[i]+fnr[i])/2
def metrics(s_test, y_test_type, thr):
    """y_test_type: 0 live, >0 attack type. APCER = max over attack types (ISO 30107-3)."""
    live=y_test_type==0
    bpcer=np.mean(s_test[live]<thr)
    ap={int(t):float(np.mean(s_test[y_test_type==t]>=thr)) for t in np.unique(y_test_type[~live])}
    apcer=max(ap.values()); apcer_all=np.mean(s_test[~live]>=thr)
    auc=roc_auc_score(live,s_test); _,eer=eer_threshold(s_test,live)
    return dict(APCER=apcer*100, BPCER=bpcer*100, ACER=(apcer+bpcer)*50, HTER=(apcer_all+bpcer)*50, AUC=auc*100, EER=eer*100, APCER_types={k:v*100 for k,v in ap.items()})

class Affine(PCATP):
    def _build(self,Z,y):
        E=l2n(Z@self.W.T); self.mu={c:E[y==c].mean(0) for c in np.unique(y)}; self.Q={c:self._basis(E[y==c]-self.mu[c]) for c in np.unique(y)}
    def add_class(self,X,label,retrain_iters=0):
        E=l2n(self._prep(X)@self.W.T); self.mu[label]=E.mean(0); self.Q[label]=self._basis(E-self.mu[label]) if len(E)>1 else np.zeros((E.shape[1],0)); return self
    def score(self,X):
        E=l2n(self._prep(X)@self.W.T)
        def res(c): D=E-self.mu[c]; P=D@self.Q[c]; return (D**2).sum(1)-(P**2).sum(1)
        live=res(0)
        if self.mode=='one': return -live
        return np.min(np.stack([res(c) for c in self.Q if c!=0]),0)-live
