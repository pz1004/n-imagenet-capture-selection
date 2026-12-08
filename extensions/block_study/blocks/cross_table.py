"""Render the extended window-placement comparison from both models' saved draws."""
from config import *
cols=['model','n_complete','request_overlap','section','metric','point_pp','whole_lo','whole_hi']
allrows=[];lines=[]
for m in ('convnext','eventclip'):
    d=json.loads((RESULT/f'crossing_{m}.json').read_text());rows=d['rows']
    for r in rows:
        sec,key=r['metric'].split('.',1)
        allrows.append([m,d['n_common'],d['request_overlap'],sec,key,r['point_pp'],r['whole_class_lo'],r['whole_class_hi']])
    lines.append(m+' overlap '+str(d['request_overlap'])+' common '+str(d['n_common'])+'\n')
    for r in rows[:4]+rows[6:8]:
        lines.append(f"{r['metric']} {r['point_pp']:+.3f} [{r['whole_class_lo']:+.3f},{r['whole_class_hi']:+.3f}]\n")
with (RESULT/'crossing.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(cols);w.writerows(allrows)
print(''.join(lines))
