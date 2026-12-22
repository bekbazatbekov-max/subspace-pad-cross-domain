"""Few-shot enrolment experiments of the paper (Tables 1-2, Fig. 2) from saved features, on a CPU.
Re-implements the analysis cell of notebooks/paper4_step2_backbones_targets.ipynb with numpy/scikit-learn.

Usage:
  python analysis/enrolment.py FEAT_DIR TAG [--targets OULU RA] [--draws 20] [--out results/enrolment_TAG.csv]
FEAT_DIR holds feat_{TAG}_celeba.npz, feat_{TAG}_OULU.npz, feat_{TAG}_RA.npz written by the step-2 notebook
(F = pooled backbone features, L = network logits, rows in the order of splits/*.csv). TAG is e.g. r18_s0.
Feature files are not distributed (they are derived from licensed face data); rebuild them with the notebook."""
import argparse, os, sys, numpy as np, pandas as pd
from sklearn.metrics import roc_curve
from sklearn.linear_model import LogisticRegression

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
R, KS, LR_KS, LR_DRAWS = 20, [1, 2, 5, 10, 20], [5, 10, 20], 10

def nrm(A): A = A.astype(np.float32); return A / np.linalg.norm(A, axis=1, keepdims=True)
def affine(X, r=R):
    mu = X.mean(0); r = min(r, len(X) - 1); return mu, np.linalg.svd(X - mu, full_matrices=False)[2][:r].T
def resid(X, sub):
    mu, U = sub; D = X - mu; return np.linalg.norm(D - (D @ U) @ U.T, axis=1)
def score(lives, atts): return np.min(atts, 0) - np.min(lives, 0)
def eer_t(s, l):
    fpr, tpr, thr = roc_curve(l, s); fnr = 1 - tpr; i = np.nanargmin(np.abs(fnr - fpr)); return 100 * (fpr[i] + fnr[i]) / 2, thr[i]
def vagg(s, video, live):
    d = pd.DataFrame(dict(v=video, s=s, l=live)).groupby('v').agg(s=('s', 'mean'), l=('l', 'first')); return d.s.values, d.l.values
def hter(s, l, t): return 50 * (np.mean(s[~l] >= t) + np.mean(s[l] < t))

def load_targets():
    o = pd.read_csv(os.path.join(ROOT, 'splits/oulu_npu_frames.csv'))
    live = o.ftype.values == 1
    T = {'OULU': dict(video=(o.split + '/' + o.video).values, live=live, typ=np.where(live, 0, o.ftype.values - 1),
                      pool=o.split.values == 'Train', test=o.split.values == 'Dev')}
    r = pd.read_csv(os.path.join(ROOT, 'splits/replay_attack_frames.csv'))
    T['RA'] = dict(video=r.video.values, live=r.typ.values == 0, typ=r.typ.values, pool=r.split.values == 'train', test=r.split.values == 'test')
    return T

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('feat_dir'); ap.add_argument('tag')
    ap.add_argument('--targets', nargs='+', default=['OULU', 'RA']); ap.add_argument('--draws', type=int, default=20); ap.add_argument('--out')
    a = ap.parse_args()
    im = pd.read_csv(os.path.join(ROOT, 'splits/celeba_spoof_images.csv'))
    cs, ct = im.split.values, im.spoof_type.values; cl = ct == 0; tr, dv, tc = cs == 'train', cs == 'devel', cs == 'test'
    zc = np.load(os.path.join(a.feat_dir, f'feat_{a.tag}_celeba.npz')); XC, nat_c = nrm(zc['F']), zc['L']
    src = {t: affine(XC[tr & (ct == t)]) for t in range(11)}; RC = {t: resid(XC, src[t]) for t in range(11)}
    TG = load_targets(); rows = []
    for tname in a.targets:
        T = TG[tname]; zt = np.load(os.path.join(a.feat_dir, f'feat_{a.tag}_{tname}.npz')); XT, nat_t = nrm(zt['F']), zt['L']
        RT = {t: resid(XT, src[t]) for t in range(11)}; te = T['test']; rng = np.random.default_rng(0)
        def rec(method, K, d, sc, st, t_old=None, t_new=None):
            sv, lv = vagg(st[te], T['video'][te], T['live'][te])
            r = dict(tag=a.tag, target=tname, method=method, K=K, draw=d, tgt_EER=eer_t(sv, lv)[0], src_EER=eer_t(sc[tc], cl[tc])[0])
            if t_old is not None: r.update(tgt_HTER_oldthr=hter(sv, lv, t_old), tgt_HTER_newthr=hter(sv, lv, t_new), src_HTER_newthr=hter(sc[tc], cl[tc], t_new))
            rows.append(r)
        rec('native', 0, 0, nat_c, nat_t)
        s0c, s0t = score([RC[0]], [RC[t] for t in range(1, 11)]), score([RT[0]], [RT[t] for t in range(1, 11)])
        t0 = eer_t(s0c[dv], cl[dv])[1]; rec('affine_src', 0, 0, s0c, s0t, t0, t0)
        vids = pd.DataFrame(dict(v=T['video'], t=T['typ'], p=T['pool'])).query('p').drop_duplicates('v'); types = sorted(set(T['typ']))
        for K in KS:
            for d in range(a.draws):
                pick = {t: rng.choice(vids.v[vids.t == t].values, min(K, (vids.t == t).sum()), replace=False) for t in types}
                enr = {t: np.isin(T['video'], pick[t]) for t in types}; ea = np.any(list(enr.values()), 0)
                new = {t: affine(XT[enr[t]]) for t in types}
                NC = {t: resid(XC, new[t]) for t in types}; NT = {t: resid(XT, new[t]) for t in types}
                V = {'affine_src+tgt_attacks': ([RC[0]], [RC[t] for t in range(1, 11)] + [NC[t] for t in types if t], [RT[0]], [RT[t] for t in range(1, 11)] + [NT[t] for t in types if t]),
                     'affine_src+tgt_all': ([RC[0], NC[0]], [RC[t] for t in range(1, 11)] + [NC[t] for t in types if t], [RT[0], NT[0]], [RT[t] for t in range(1, 11)] + [NT[t] for t in types if t]),
                     'affine_tgt_only': ([NC[0]], [NC[t] for t in types if t], [NT[0]], [NT[t] for t in types if t])}
                for name, (cL, cA, tL, tA) in V.items():
                    sc, st = score(cL, cA), score(tL, tA); t1 = eer_t(sc[dv], cl[dv])[1]
                    t2 = eer_t(np.r_[sc[dv], st[ea]], np.r_[cl[dv], T['live'][ea]])[1]; rec(name, K, d, sc, st, t1, t2)
                if K in LR_KS and d < LR_DRAWS:      # logistic regression retrained on source + enrolled target frames
                    Xs = np.r_[XC[tr], XT[ea]]; ys = np.r_[cl[tr], T['live'][ea]]; n_s, n_t = tr.sum(), ea.sum()
                    pw = np.r_[np.full(n_s, 1.0), np.full(n_t, 0.1 * n_s / n_t)]; cw = np.where(ys, 0.5 / ys.mean(), 0.5 / (1 - ys.mean()))
                    # tol=1e-8: the default tolerance stops far from the optimum with these sample weights
                    m = LogisticRegression(C=100, max_iter=10000, tol=1e-8).fit(Xs, ys, sample_weight=pw * cw)
                    sc, st = m.decision_function(XC), m.decision_function(XT)
                    rec('logreg_src+tgt', K, d, sc, st, eer_t(sc[dv], cl[dv])[1], eer_t(np.r_[sc[dv], st[ea]], np.r_[cl[dv], T['live'][ea]])[1])
            print(tname, 'K', K, 'done', flush=True)
    out = a.out or os.path.join(ROOT, f'results/enrolment_{a.tag}.csv'); pd.DataFrame(rows).to_csv(out, index=False); print('saved', out)

if __name__ == '__main__': main()
