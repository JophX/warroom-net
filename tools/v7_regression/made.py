import json, sys, collections, statistics as st
g=collections.defaultdict(collections.Counter); last=collections.defaultdict(int)
for l in open(sys.argv[1]):
    r=json.loads(l.replace('NaN','null'))
    if r['type'] in ('queue_unit','construct') and r.get('tmpl'):
        fr=r['frame']
        g[r['file']][(r['type'],r['tmpl'],'all')]+=1
        if fr<=5*60*60: g[r['file']][(r['type'],r['tmpl'],'5min')]+=1
    last[r['file']]=max(last[r['file']], r['frame'])
keys=collections.Counter()
for f,c in g.items(): keys.update(c.keys())
n=len(last); print(sys.argv[1],'games',n,'median length min',st.median(last.values())/3600)
for k,_ in sorted(keys.items(), key=lambda x:-x[1])[:60]:
    if k[2]!='5min': continue
    v=[g[f][k] for f in last]
    if 'Dozer' in k[1] or 'Ranger' in k[1] or 'Supply' in k[1] or 'Barracks' in k[1] or 'Power' in k[1] or 'Humvee' in k[1] or 'Missile' in k[1] or 'Chinook' in k[1]:
        va=[g[f][(k[0],k[1],'all')] for f in last]
        print(f"  {k[1]:38s} by 5:00 mean {sum(v)/n:.2f} | whole game mean {sum(va)/n:.2f}")
