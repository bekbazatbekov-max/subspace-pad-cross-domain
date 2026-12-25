"""Additional experiments (revision): ablations of the enrolled classes and of the subspace rank, a threshold set on
held-out enrolment videos, video scores for paired bootstrap tests, and enrolment of two target domains together.
Uses the same random draws of enrolment videos as analysis/enrolment.py (rng(0) per network and target).

Usage: python analysis/extra_experiments.py FEAT_DIR r18_s0 [r18_s1 ...] [--out-dir results]
Writes results/extra_{tag}.csv (one row per head, K and draw) and results/videoscores_{tag}.pkl (for bootstrap.py)."""
import argparse, os, sys, re, pickle, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); sys.path.insert(0, os.path.join(ROOT, 'analysis'))
from enrolment import nrm, affine, resid, score, eer_t, load_targets, KS

RANKS = [0, 5, 10, 20, 40]          # rank 0 = class mean only (nearest-prototype head)
BOOT_KS, BOOT_DRAWS = [5, 10, 20], 10

def subject(video, tname):
    if tname == 'OULU': return int(video.split('/')[-1].split('_')[2])
    return int(re.search(r'client(\d+)', video).group(1))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('feat_dir'); ap.add_argument('tags', nargs='+'); ap.add_argument('--out-dir', default=os.path.join(ROOT, 'results'))
    ap.add_argument('--draws', type=int, default=20); a = ap.parse_args()
    im = pd.read_csv(os.path.join(ROOT, 'splits/celeba_spoof_images.csv'))
    cs, ct = im.split.values, im.spoof_type.values; cl = ct == 0; tr, dv, tc = cs == 'train', cs == 'devel', cs == 'test'
    TG = load_targets()
    for tag in a.tags:
        XC = nrm(np.load(os.path.join(a.feat_dir, f'feat_{tag}_celeba.npz'))['F'])
        XT = {t: nrm(np.load(os.path.join(a.feat_dir, f'feat_{tag}_{t}.npz'))['F']) for t in TG}
        src = {r: {t: affine(XC[tr & (ct == t)], r) for t in range(11)} for r in RANKS}
        RC = {r: {t: resid(XC, src[r][t]) for t in range(11)} for r in RANKS}
        RT = {tn: {r: {t: resid(XT[tn], src[r][t]) for t in range(11)} for r in RANKS} for tn in TG}
        rows, vscores, picks_all = [], [], {}
        # video-level helpers per target
        VI = {}
        for tn, T in TG.items():
            te = T['test']; v = pd.DataFrame(dict(v=T['video'][te], l=T['live'][te], t=T['typ'][te])).reset_index(drop=True)
            codes, uniq = pd.factorize(v.v); g = v.groupby(codes).first()
            VI[tn] = dict(codes=codes, n=len(uniq), live=g.l.values, typ=g.t.values, subj=np.array([subject(x, tn) for x in uniq]))
        def vscore(tn, st):
            I = VI[tn]; s = st[TG[tn]['test']]; return np.bincount(I['codes'], s, I['n']) / np.bincount(I['codes'], None, I['n'])
        def rec(tn, method, K, d, sc, st, thr=None):
            I = VI[tn]; sv = vscore(tn, st); r = dict(tag=tag, target=tn, method=method, K=K, draw=d, tgt_EER=eer_t(sv, I['live'])[0], src_EER=eer_t(sc[tc], cl[tc])[0])
            for k, t in (thr or {}).items():
                bp = 100 * np.mean(sv[I['live']] < t); ap_ = [100 * np.mean(sv[I['typ'] == c] >= t) for c in sorted(set(I['typ'])) if c]
                r[f'BPCER_{k}'] = bp; r[f'APCER_{k}'] = 100 * np.mean(sv[~I['live']] >= t); r[f'APCERmax_{k}'] = max(ap_); r[f'HTER_{k}'] = (bp + r[f'APCER_{k}']) / 2
            rows.append(r); return sv
        def thresholds(sc, st, ea, live_t, extra=None):
            t_old = eer_t(sc[dv], cl[dv])[1]; t_new = eer_t(np.r_[sc[dv], st[ea]], np.r_[cl[dv], live_t[ea]])[1]
            th = dict(old=t_old, new=t_new)
            if extra is not None: th['heldout'] = eer_t(np.r_[sc[dv], extra[0]], np.r_[cl[dv], extra[1]])[1]
            return th
        for tn, T in TG.items():
            X = XT[tn]; R = RT[tn]; rng = np.random.default_rng(0); types = sorted(set(T['typ']))
            vids = pd.DataFrame(dict(v=T['video'], t=T['typ'], p=T['pool'])).query('p').drop_duplicates('v'); picks_all[tn] = {}
            for K in KS:
                for d in range(a.draws):
                    pick = {t: rng.choice(vids.v[vids.t == t].values, min(K, (vids.t == t).sum()), replace=False) for t in types}
                    picks_all[tn][(K, d)] = pick
                    enr = {t: np.isin(T['video'], pick[t]) for t in types}; ea = np.any(list(enr.values()), 0)
                    new = {r: {t: affine(X[enr[t]], r) for t in types} for r in RANKS}
                    NC = {r: {t: resid(XC, new[r][t]) for t in types} for r in RANKS}; NT = {r: {t: resid(X, new[r][t]) for t in types} for r in RANKS}
                    # held-out threshold (K >= 2): subspaces from one half of the enrolled videos score the frames of the other half
                    ho = None
                    if K >= 2:
                        hs, hl = [], []
                        for f in range(2):
                            sub = {t: affine(X[np.isin(T['video'], pick[t][(np.arange(len(pick[t])) % 2) != f])], 20) for t in types}
                            held = np.isin(T['video'], np.concatenate([pick[t][(np.arange(len(pick[t])) % 2) == f] for t in types]))
                            Xh = X[held]; Rh = {t: resid(Xh, sub[t]) for t in types}
                            s = score([RT[tn][20][0][held], Rh[0]], [R[20][t][held] for t in range(1, 11)] + [Rh[t] for t in types if t])
                            hs.append(s); hl.append(T['live'][held])
                        ho = (np.concatenate(hs), np.concatenate(hl))
                    for r in RANKS:
                        sc = score([RC[r][0], NC[r][0]], [RC[r][t] for t in range(1, 11)] + [NC[r][t] for t in types if t])
                        st = score([R[r][0], NT[r][0]], [R[r][t] for t in range(1, 11)] + [NT[r][t] for t in types if t])
                        sv = rec(tn, f'all_r{r}', K, d, sc, st, thresholds(sc, st, ea, T['live'], ho if r == 20 else None))
                        if r == 20 and K in BOOT_KS and d < BOOT_DRAWS: vscores.append(dict(target=tn, method='all_r20', K=K, draw=d, s=sv))
                    # only live faces of the new domain
                    sc = score([RC[20][0], NC[20][0]], [RC[20][t] for t in range(1, 11)]); st = score([R[20][0], NT[20][0]], [R[20][t] for t in range(1, 11)])
                    rec(tn, 'live_only', K, d, sc, st, thresholds(sc, st, ea, T['live']))
                    # one merged attack class for the new domain
                    am = affine(X[ea & ~T['live']], 20); ac, at = resid(XC, am), resid(X, am)
                    sc = score([RC[20][0], NC[20][0]], [RC[20][t] for t in range(1, 11)] + [ac]); st = score([R[20][0], NT[20][0]], [R[20][t] for t in range(1, 11)] + [at])
                    rec(tn, 'merged_attack', K, d, sc, st, thresholds(sc, st, ea, T['live']))
                    # target only (for the bootstrap comparison)
                    if K in BOOT_KS and d < BOOT_DRAWS:
                        sc = score([NC[20][0]], [NC[20][t] for t in types if t]); st = score([NT[20][0]], [NT[20][t] for t in types if t])
                        vscores.append(dict(target=tn, method='tgt_only', K=K, draw=d, s=rec(tn, 'tgt_only', K, d, sc, st)))
                        Xs = np.r_[XC[tr], X[ea]]; ys = np.r_[cl[tr], T['live'][ea]]; n_s, n_t = tr.sum(), ea.sum()
                        pw = np.r_[np.full(n_s, 1.0), np.full(n_t, 0.1 * n_s / n_t)]; cw = np.where(ys, 0.5 / ys.mean(), 0.5 / (1 - ys.mean()))
                        m = LogisticRegression(C=100, max_iter=10000, tol=1e-8).fit(Xs, ys, sample_weight=pw * cw)
                        sc, st = m.decision_function(XC), m.decision_function(X)
                        vscores.append(dict(target=tn, method='logreg', K=K, draw=d, s=rec(tn, 'logreg', K, d, sc, st, thresholds(sc, st, ea, T['live']))))
                print(tag, tn, 'K', K, flush=True)
        # two target domains enrolled together (same draws as above); one threshold for all domains
        O, A = TG['OULU'], TG['RA']
        for K in [5, 10, 20]:
            for d in range(a.draws):
                lv_c, at_c, lv_t, at_t, ea_s, ea_l = [RC[20][0]], [RC[20][t] for t in range(1, 11)], {tn: [RT[tn][20][0]] for tn in TG}, {tn: [RT[tn][20][t] for t in range(1, 11)] for tn in TG}, [], []
                for tn in TG:
                    T = TG[tn]; pick = picks_all[tn][(K, d)]
                    for t, vv in pick.items():
                        sub = affine(XT[tn][np.isin(T['video'], vv)], 20)
                        (lv_c if t == 0 else at_c).append(resid(XC, sub))
                        for tn2 in TG: (lv_t[tn2] if t == 0 else at_t[tn2]).append(resid(XT[tn2], sub))
                sc = score(lv_c, at_c); st = {tn: score(lv_t[tn], at_t[tn]) for tn in TG}
                ea = {tn: np.isin(TG[tn]['video'], np.concatenate(list(picks_all[tn][(K, d)].values()))) for tn in TG}
                t_new = eer_t(np.r_[sc[dv], st['OULU'][ea['OULU']], st['RA'][ea['RA']]], np.r_[cl[dv], O['live'][ea['OULU']], A['live'][ea['RA']]])[1]
                for tn in TG: rec(tn, 'two_domains', K, d, sc, st[tn], dict(old=eer_t(sc[dv], cl[dv])[1], new=t_new))
            print(tag, 'two domains K', K, flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(a.out_dir, f'extra_{tag}.csv'), index=False)
        pickle.dump(dict(videos={tn: dict(live=VI[tn]['live'], subj=VI[tn]['subj'], typ=VI[tn]['typ']) for tn in TG}, scores=vscores),
                    open(os.path.join(a.out_dir, f'videoscores_{tag}.pkl'), 'wb'))
        print('saved', tag, flush=True)

if __name__ == '__main__': main()
