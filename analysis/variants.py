"""Table 3: subspace variants PCA-P, PCA-TP, Affine-P, Affine-TP on ResNet-18 features (CLAFIC-, SIMCA- and PCA-TP-type heads).
d, q (and the triplet step size/margin for -TP) are chosen on the CelebA-Spoof development set; then K videos per target class are enrolled.
Usage: python analysis/variants.py FEAT_DIR {OULU,RA} [--arch r18] [--seeds 0 1 2] [--draws 10] [--out results/variants_<target>.csv]"""
import argparse, os, sys, copy, itertools, time, numpy as np, pandas as pd
from sklearn.metrics import roc_curve
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); sys.path.insert(0, os.path.join(ROOT, 'analysis', 'lib')); sys.path.insert(0, os.path.join(ROOT, 'analysis'))
from pcatp import PCATP, Affine, l2n
from select_hp import GRID_D, GRID_Q, GRID_W
from enrolment import load_targets
LIVE_T = 100
class Multi:
    """Scores a fitted PCATP/Affine model that may contain several live classes (0 and LIVE_T)."""
    def __init__(s, base): s.b = base
    def score(s, X):
        b = s.b; E = l2n(b._prep(X) @ b.W.T); lv = [c for c in b.Q if c in (0, LIVE_T)]; at = [c for c in b.Q if c not in (0, LIVE_T)]
        if isinstance(b, Affine):
            def res(c): D = E - b.mu[c]; P = D @ b.Q[c]; return (D ** 2).sum(1) - (P ** 2).sum(1)
            return np.min(np.stack([res(c) for c in at]), 0) - np.min(np.stack([res(c) for c in lv]), 0)
        pr = lambda c: ((E @ b.Q[c]) ** 2).sum(1)
        return np.max(np.stack([pr(c) for c in lv]), 0) - np.max(np.stack([pr(c) for c in at]), 0)
def eer(s, l):
    fpr, tpr, thr = roc_curve(l, s); fnr = 1 - tpr; i = np.nanargmin(np.abs(fnr - fpr)); return 100 * (fpr[i] + fnr[i]) / 2, thr[i]
def hter(s, l, t): return 50 * (np.mean(s[~l] >= t) + np.mean(s[l] < t))
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('feat_dir'); ap.add_argument('target', choices=['OULU', 'RA'])
    ap.add_argument('--arch', default='r18'); ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--draws', type=int, default=10); ap.add_argument('--out'); a = ap.parse_args()
    im = pd.read_csv(os.path.join(ROOT, 'splits/celeba_spoof_images.csv')); cs, ct = im.split.values, im.spoof_type.values; cl = ct == 0
    tr, dv, tc = cs == 'train', cs == 'devel', cs == 'test'
    T = load_targets()[a.target]; ovid, olive, otyp, pool, te = T['video'], T['live'], T['typ'], T['pool'], T['test']; ntyp = len(set(otyp))
    def vagg(s, m):
        d = pd.DataFrame(dict(v=ovid[m], s=s, l=olive[m])).groupby('v').agg(s=('s', 'mean'), l=('l', 'first')); return d.s.values, d.l.values
    out = a.out or os.path.join(ROOT, f'results/variants_{a.target.lower()}.csv'); rows = []; t0 = time.time()
    for seed in a.seeds:
        FC = np.load(os.path.join(a.feat_dir, f'feat_{a.arch}_s{seed}_celeba.npz'))['F'].astype(np.float32)
        FO = np.load(os.path.join(a.feat_dir, f'feat_{a.arch}_s{seed}_{a.target}.npz'))['F'].astype(np.float32)
        for fam, Cls in [('PCA', PCATP), ('Affine', Affine)]:
            best = None
            for d, q in itertools.product(GRID_D, GRID_Q):
                m = Cls(d=d, q=q, use_W=False).fit(FC[tr], ct[tr]); e = eer(m.score(FC[dv]), cl[dv])[0]
                if best is None or e < best[0]: best = (e, d, q)
            _, d0, q0 = best; hpW = None
            for lr, al in GRID_W[1:]:
                m = Cls(d=d0, q=q0, use_W=True, iters=3000, lr=lr, alpha=al, seed=seed).fit(FC[tr], ct[tr]); e = eer(m.score(FC[dv]), cl[dv])[0]
                if hpW is None or e < hpW[0]: hpW = (e, lr, al)
            print(seed, fam, 'P: d', d0, 'q', q0, 'dev', round(best[0], 2), '| TP lr', hpW[1], 'al', hpW[2], 'dev', round(hpW[0], 2), f'{time.time() - t0:.0f}s', flush=True)
            for var, kw in [('P', dict(use_W=False)), ('TP', dict(use_W=True, iters=3000, lr=hpW[1], alpha=hpW[2], seed=seed))]:
                base = Cls(d=d0, q=q0, **kw).fit(FC[tr], ct[tr]); name = f'{fam}-{var}'
                s_c, s_o = Multi(base).score(FC), Multi(base).score(FO)
                rows.append(dict(seed=seed, method=name, K=0, draw=0, d=d0, q=q0, tgt_EER=eer(*vagg(s_o[te], te))[0], src_EER=eer(s_c[tc], cl[tc])[0]))
                rng = np.random.default_rng(seed); vids = pd.DataFrame(dict(v=ovid, t=otyp, p=pool)).query('p').drop_duplicates('v')
                for K in [1, 5, 10, 20]:
                    for dr in range(a.draws):
                        b = copy.deepcopy(base); ea = np.zeros(len(FO), bool)
                        for t in range(ntyp):
                            pick = rng.choice(vids.v[vids.t == t].values, K, replace=False); m_ = np.isin(ovid, pick); ea |= m_
                            b.add_class(FO[m_], LIVE_T if t == 0 else 200 + t)
                        M_ = Multi(b); sc, so = M_.score(FC), M_.score(FO)
                        t2 = eer(np.r_[sc[dv], so[ea]], np.r_[cl[dv], olive[ea]])[1]; sv, lv = vagg(so[te], te)
                        rows.append(dict(seed=seed, method=name, K=K, draw=dr, d=d0, q=q0, tgt_EER=eer(sv, lv)[0], src_EER=eer(sc[tc], cl[tc])[0], tgt_HTER_newthr=hter(sv, lv, t2)))
            pd.DataFrame(rows).to_csv(out, index=False)
    R = pd.DataFrame(rows); print(R.groupby(['method', 'K'])[['tgt_EER', 'src_EER']].mean().round(1).unstack('method').to_string())
if __name__ == '__main__': main()
