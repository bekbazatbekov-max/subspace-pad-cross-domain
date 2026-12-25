"""Fig. 2: target EER and CelebA-Spoof test EER against K (ResNet-18, mean +- s.d. over seeds).
Usage: python analysis/make_fig2.py [results/results_all.csv] [Fig2.pdf] [results/finetune_results.csv]"""
import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
src = sys.argv[1] if len(sys.argv) > 1 else 'results/results_all.csv'; out = sys.argv[2] if len(sys.argv) > 2 else 'Fig2.pdf'
ftp = sys.argv[3] if len(sys.argv) > 3 else 'results/finetune_results.csv'
d = pd.read_csv(src); d = d[d.tag.str.startswith('r18_')]
g = d.groupby(['tag', 'target', 'method', 'K'])[['tgt_EER', 'src_EER']].mean().reset_index()
a = g.groupby(['target', 'method', 'K'])[['tgt_EER', 'src_EER']].agg(['mean', 'std'])
import os
fa = None
if os.path.exists(ftp):
    f = pd.read_csv(ftp); fg = f.groupby(['tag', 'target', 'method', 'K'])[['tgt_EER', 'src_EER']].mean().reset_index()
    fa = fg.groupby(['target', 'method', 'K'])[['tgt_EER', 'src_EER']].agg(['mean', 'std'])
FTM = [('ft_rehearsal', 'Fine-tuning with source rehearsal (5 draws)', 'tab:red', 'v', '-'), ('ft_tgt', 'Fine-tuning, target frames only (5 draws)', 'tab:orange', 'P', '--')]
M = [('affine_src+tgt_all', 'Subspace head: source + target live and attack classes (ours)', 'k', 'o', '-'),
     ('affine_src+tgt_attacks', 'Subspace head: source + target attack classes only', '0.45', 's', '--'),
     ('affine_tgt_only', 'Subspace head: target classes only (source discarded)', '0.6', '^', ':'),
     ('logreg_src+tgt', 'Logistic regression retrained on source + target', '0.25', 'D', '-.')]
plt.rcParams.update({'font.size': 8, 'font.family': 'serif'})
fig, ax = plt.subplots(2, 2, figsize=(7.2, 4.8), sharex=True)
Ks = [0, 1, 2, 5, 10, 20]; xp = {k: i for i, k in enumerate(Ks)}
for j, (t, title) in enumerate([('OULU', 'OULU-NPU (Dev subjects)'), ('RA', 'Replay-Attack (test set)')]):
    for row, col in enumerate(['tgt_EER', 'src_EER']):
        A = ax[row, j]
        for m, lab, c, mk, ls in M:
            s = a.loc[(t, m)][col]; ks = list(s.index)
            if m.startswith('affine_src'): s0 = a.loc[(t, 'affine_src', 0)][col]; ks = [0] + ks; mu = np.r_[s0['mean'], s['mean']]; sd = np.r_[s0['std'], s['std']]
            else: mu, sd = s['mean'].values, s['std'].values
            A.errorbar([xp[k] for k in ks], mu, sd, color=c, marker=mk, ls=ls, ms=3.5, lw=1, capsize=2, label=lab)
        if fa is not None:
            for m, lab, c, mk, ls in FTM:
                q = fa.loc[(t, m)][col]; A.errorbar([xp[k] for k in q.index], q['mean'], q['std'], color=c, marker=mk, ls=ls, ms=3.5, lw=1, capsize=2, label=lab)
        nat = a.loc[(t, 'native', 0)][col]['mean']; A.axhline(nat, color='0.5', lw=0.8, ls=(0, (1, 2)))
        if row == 0: A.text(len(Ks) - 1 + 0.1, nat, 'network\nclassifier', fontsize=6, color='0.4', va='center')
        A.set_xticks(range(len(Ks))); A.set_xticklabels(Ks); A.grid(alpha=0.25)
        if row == 0: A.set_title(title)
        if row == 1: A.set_xlabel('Target videos per class used for enrolment, K'); A.set_ylim(0, None)
    ax[0, 0].set_ylabel('Target EER (%)'); ax[1, 0].set_ylabel('CelebA-Spoof test EER (%)\nafter enrolment')
h, l = ax[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=2, fontsize=6.5, frameon=False)
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(out, bbox_inches='tight'); print('saved', out)
