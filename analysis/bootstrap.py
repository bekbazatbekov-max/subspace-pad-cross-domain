"""Paired bootstrap over test subjects for the difference in video-level target EER between two heads.
The same enrolment draws are used by both heads; the statistic is the mean EER difference over seeds and draws.
Usage: python analysis/bootstrap.py results/videoscores_r18_s*.pkl [--n 1000]"""
import argparse, pickle, numpy as np, pandas as pd
from sklearn.metrics import roc_curve

def eer_w(s, l, w):
    fpr, tpr, _ = roc_curve(l, s, sample_weight=w); fnr = 1 - tpr; i = np.nanargmin(np.abs(fnr - fpr)); return 100 * (fpr[i] + fnr[i]) / 2

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('files', nargs='+'); ap.add_argument('--n', type=int, default=1000); a = ap.parse_args()
    P = [pickle.load(open(f, 'rb')) for f in a.files]; V = P[0]['videos']
    S = pd.concat([pd.DataFrame(p['scores']).assign(run=i) for i, p in enumerate(P)])
    rng = np.random.default_rng(0); out = []
    for tn in ['OULU', 'RA']:
        live, subj = V[tn]['live'], V[tn]['subj']; us = np.unique(subj); idx = np.searchsorted(us, subj)
        W = np.stack([np.bincount(rng.choice(len(us), len(us)), minlength=len(us))[idx] for _ in range(a.n)])   # video weights per resample
        for K in sorted(S.K.unique()):
            for m1, m2 in [('all_r20', 'logreg'), ('all_r20', 'tgt_only')]:
                q = S[(S.target == tn) & (S.K == K)]
                pairs = [(r.s, q[(q.method == m2) & (q.run == r.run) & (q.draw == r.draw)].s.iloc[0]) for r in q[q.method == m1].itertuples()]
                obs = np.mean([eer_w(s1, live, None) - eer_w(s2, live, None) for s1, s2 in pairs])
                bs = np.array([np.mean([eer_w(s1, live, w) - eer_w(s2, live, w) for s1, s2 in pairs]) for w in W])
                lo, hi = np.percentile(bs, [2.5, 97.5]); p = 2 * min(np.mean(bs <= 0), np.mean(bs >= 0))
                out.append(dict(target=tn, K=K, comparison=f'{m1} - {m2}', diff=round(obs, 2), ci_low=round(lo, 2), ci_high=round(hi, 2), p_boot=round(p, 3), n_pairs=len(pairs)))
                print(out[-1], flush=True)
    pd.DataFrame(out).to_csv('results/bootstrap_r18.csv', index=False)

if __name__ == '__main__': main()
