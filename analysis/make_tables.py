"""Aggregate results_all.csv into the numbers of Tables 1-2 of the paper.
Mean over draws per seed, then mean +- s.d. over the three seeds."""
import sys, pandas as pd
d = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else 'results/results_all.csv')
d['arch'] = d.tag.str.split('_').str[0]
num = ['tgt_EER', 'src_EER', 'tgt_HTER_oldthr', 'tgt_HTER_newthr']
g = d.groupby(['arch', 'tag', 'target', 'method', 'K'])[num].mean().reset_index()
a = g.groupby(['arch', 'target', 'method', 'K'])[num].agg(['mean', 'std', 'min', 'max'])
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 500)
for col in num:
    t = a[col]; s = t['mean'].round(1).astype(str) + ' ± ' + t['std'].round(1).astype(str)
    print('=====', col); print(s.unstack(['arch', 'target']).to_string())
print('===== src_EER range over seeds (min-max)')
print((a['src_EER']['min'].round(1).astype(str) + '-' + a['src_EER']['max'].round(1).astype(str)).unstack(['arch', 'target']).to_string())
