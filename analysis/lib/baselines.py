import numpy as np
from sklearn.decomposition import PCA
from sklearn.svm import SVC, OneClassSVM
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import NearestNeighbors
from pcatp import l2n
class Base:
    def __init__(self, kind, d=100, **kw): self.kind=kind; self.d=d; self.kw=kw
    def _prep(self,X): return l2n(self.pca.transform(X))
    def fit(self,X,y):
        d=min(self.d,X.shape[0]-1,X.shape[1]); self.pca=PCA(d,random_state=0).fit(X); Z=self._prep(X); live=(y==0)
        k=self.kind
        if k=='svm': self.m=SVC(kernel='rbf',C=self.kw.get('C',10),gamma='scale',class_weight='balanced').fit(Z,live)
        elif k=='logreg': self.m=LogisticRegression(C=self.kw.get('C',1),max_iter=3000,class_weight='balanced').fit(Z,live)
        elif k=='lda': self.m=LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto').fit(Z,live)
        elif k=='knn':
            self.nl=NearestNeighbors(n_neighbors=1).fit(Z[live]); self.na=NearestNeighbors(n_neighbors=1).fit(Z[~live])
        elif k=='ocsvm': self.m=OneClassSVM(nu=self.kw.get('nu',0.1),gamma='scale').fit(Z[live])
        elif k=='maha':
            Zl=Z[live]; self.mu=Zl.mean(0); C=np.cov(Zl,rowvar=False)+1e-3*np.eye(Zl.shape[1]); self.P=np.linalg.inv(C)
        return self
    def score(self,X):
        Z=self._prep(X); k=self.kind
        if k in('svm','logreg','lda'): return self.m.decision_function(Z)
        if k=='knn': return self.na.kneighbors(Z)[0][:,0]-self.nl.kneighbors(Z)[0][:,0]
        if k=='ocsvm': return self.m.decision_function(Z)
        if k=='maha': D=Z-self.mu; return -np.einsum('ij,jk,ik->i',D,self.P,D)
