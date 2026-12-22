"""Training-free subspace head for face PAD (Bazatbekov et al.).
Each class (live faces, or one attack type) is an affine subspace of L2-normalised backbone features:
mean mu_c and an orthonormal basis U_c of the first `rank` principal directions.
Score s(x) = min_attack r_a(x) - min_live r_l(x), with r_c the residual distance; higher = more live.
A new domain is enrolled by add_class() for its live faces and attack types; nothing else changes."""
import numpy as np

def l2n(X):
    X = np.asarray(X, dtype=np.float32)
    return X / np.linalg.norm(X, axis=1, keepdims=True)

class SubspaceHead:
    def __init__(self, rank=20):
        self.rank = rank; self.classes = []          # list of (name, live, mu, U)

    def add_class(self, X, live, name=None):
        X = l2n(X); mu = X.mean(0); r = min(self.rank, len(X) - 1)
        U = np.linalg.svd(X - mu, full_matrices=False)[2][:r].T.astype(np.float32)
        self.classes.append((name or f'class{len(self.classes)}', bool(live), mu, U)); return self

    def residuals(self, X):
        X = l2n(X); R = []
        for _, _, mu, U in self.classes:
            D = X - mu; R.append(np.linalg.norm(D - (D @ U) @ U.T, axis=1))
        return np.stack(R, 1)

    def score(self, X):
        R = self.residuals(X); live = np.array([c[1] for c in self.classes])
        return R[:, ~live].min(1) - R[:, live].min(1)

    def remove_class(self, name):
        self.classes = [c for c in self.classes if c[0] != name]; return self

    def nbytes(self):
        return sum(mu.nbytes + U.nbytes for _, _, mu, U in self.classes)
