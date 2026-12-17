# Game logic runs 60 frames per second (memory: warroom-frames-gdb); every frame -> second conversion here divides by 60.
import json, sys, collections, math
rows=[json.loads(l.replace('NaN','null')) for l in open(sys.argv[1])]
byf=collections.defaultdict(list)
for r in rows: byf[r['file']].append(r)
types=collections.Counter(r['type'] for r in rows if r['type']!='noop')
N=sum(types.values()); print(sys.argv[1], 'games',len(byf),'rows',len(rows),'non-noop',N)
print(' type share:', ', '.join(f"{k} {v/N:.3f}" for k,v in types.most_common(10)))
# transitions among non-noop
tr=collections.Counter(); prev_c=collections.Counter()
dts=[]; mu=collections.Counter(); munits=[]; pmove=[]
for f,rs in byf.items():
    rs=[r for r in rs if r['type']!='noop']; rs.sort(key=lambda r:r['frame'])
    for a,b in zip(rs,rs[1:]):
        tr[(a['type']=='move', b['type']=='move')]+=1
        if a['type']=='move' and b['type']=='move': dts.append((b['frame']-a['frame'])/60)
    for r in rs:
        if r['type']=='move':
            mu.update(set(r['units'])); munits.append(len(r['units']))
            if r.get('pt1') is not None: pmove.append(r['pt1'])
pmm=tr[(True,True)]/max(1,tr[(True,True)]+tr[(True,False)]); pnm=tr[(False,True)]/max(1,tr[(False,True)]+tr[(False,False)])
print(f' P(move|prev move) {pmm:.3f}  P(move|prev other) {pnm:.3f}')
dts.sort(); 
if dts: print(' move->move gap s: p10 %.2f p50 %.2f p90 %.2f'%(dts[len(dts)//10],dts[len(dts)//2],dts[9*len(dts)//10]))
nm=sum(1 for r in rows if r['type']=='move')
print(' moved unit types (share of moves containing):', ', '.join(f"{k} {v/nm:.2f}" for k,v in mu.most_common(10)))
if munits: print(' units per move mean %.2f, single-unit share %.2f'%(sum(munits)/len(munits), sum(1 for x in munits if x==1)/len(munits)))
if pmove: pmove.sort(); print(' P(type=move) at chosen moves (T=1): p10 %.2f p50 %.2f p90 %.2f mean %.2f'%(pmove[len(pmove)//10],pmove[len(pmove)//2],pmove[9*len(pmove)//10],sum(pmove)/len(pmove)))
lp=[r['pt1'] for r in rows if r['type']!='noop' and r.get('pt1')]
print(' all chosen types: mean P %.3f, share P<0.1 %.3f'%(sum(lp)/len(lp), sum(1 for x in lp if x<0.1)/len(lp)))
