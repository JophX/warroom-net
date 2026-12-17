import json, sys, glob, collections, statistics as st
for d in sys.argv[1:]:
    rows=[]
    for f in glob.glob(d+'/res.jsonl'):
        for l in open(f):
            l=l.strip()
            if l:
                try: rows.append(json.loads(l))
                except Exception: pass
    # dedupe by game id keep first
    seen={}; 
    for r in rows:
        seen.setdefault(r.get('game'), r)
    rows=[r for r in seen.values() if r.get('length_s')]
    if not rows: print(d,'none'); continue
    W=sum(1 for r in rows if r.get('won')); 
    L=sum(1 for r in rows if not r.get('won') and (r.get('stats') or {}).get('defeated'))
    T=len(rows)-W-L
    tot=collections.Counter(); mins=0
    for r in rows:
        tot.update(r.get('sent_by_type') or {}); mins+=r['length_s']/60
    S=sum(tot.values())
    me=[r.get('money_earned',0) for r in rows]; ln=[r['length_s'] for r in rows]
    print(f"== {d}: n={len(rows)} W{W} L{L} T{T}  len med {st.median(ln):.0f}s  earned med {st.median(me):.0f}  zero-earned {sum(1 for x in me if x==0)}  orders/min {S/mins:.1f}")
    print('   per-min:', ', '.join(f"{k} {v/mins:.2f}" for k,v in tot.most_common(14)))
    print('   share  :', ', '.join(f"{k} {v/S:.3f}" for k,v in tot.most_common(8)))
    ub=[(r.get('stats') or {}).get('units_built',0) for r in rows]; print('   units_built med',st.median(ub), ' lost med', st.median([r.get('units_lost',0) for r in rows]), ' destroyed med', st.median([r.get('units_destroyed',0) for r in rows]))
    lw=[r['length_s'] for r in rows if (r.get('stats') or {}).get('defeated') and not r.get('won')]
    if lw: print('   loss len med', st.median(lw))
