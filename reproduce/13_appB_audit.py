"""Appendix B: blind audits. Agreement of the blind labels with the rule, by model and prompt, in each run
(rule label -> blind label; H heads, T tails, B both, N neither)."""
import csv, collections, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import AUDIT1, AUDIT2  # noqa: E402
def rd(p): return list(csv.DictReader(open(p, newline='')))
def norm(x): 
    x=(x or '').strip().lower()
    return {'heads':'H','tails':'T','none':'N','neither':'N','both':'B'}.get(x,x)
# run 1
k1={r['id']:r for r in rd(os.path.join(AUDIT1, 'audit_key.csv'))}
b1={r['id']:r for r in rd(os.path.join(AUDIT1, 'blind_labels.csv'))}
# run 2
k2={r['id']:r for r in rd(os.path.join(AUDIT2, 'audit_key.csv'))}
b2={r['id']:r for r in rd(os.path.join(AUDIT2, 'blind_labels.csv'))}
for name,k,b in [('run1',k1,b1),('run2',k2,b2)]:
    tab=collections.defaultdict(collections.Counter)
    for i,r in k.items():
        rule=norm(r['rule']); bl=norm(b[i]['label'])
        tab[(r['model'],r['cell'])][(rule,bl)]+=1
    print('==',name)
    for key in sorted(tab):
        c=tab[key]; n=sum(c.values())
        nN=sum(v for (ru,bl),v in c.items() if ru=='N')
        dis={f'{ru}->{bl}':v for (ru,bl),v in c.items() if ru!=bl}
        print(key, 'n',n,'rule-neither',nN,'disagree',dis)
