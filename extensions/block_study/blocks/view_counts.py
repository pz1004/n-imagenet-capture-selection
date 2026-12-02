from config import *
timed=[]
for family in ['time11442','time20000']:
    for cond,action in [('vertical','first'),('vertical','continue'),('square','square')]:
        p=SCRATCH/family/cond/action/'sources.csv'
        rr=csvrows(p)
        counts={str(v):sum(int(r['views'])==v for r in rr) for v in [0,1,2]}
        keys=[r['source_id'] for r in rr if int(r['views'])==2]
        timed.append(dict(window=family,action=action,counts=counts,multiview_ids=keys))
dump(RESULT/'timed_view_counts.json',timed)
