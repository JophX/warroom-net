# Game logic runs 60 frames per second (memory: warroom-frames-gdb); every frame -> second conversion here divides by 60.
"""pro label sequence stats (kept rows, as training sees them): type share, P(move|prev move), gap, units per move"""
import json, sys, collections, random, os
import numpy as np
sys.path.insert(0, r'C:\Users\you\WarRoom_v7')
from bot import imitate as I
from bot import obs_spec as S
D = r'C:\WarRoomBot\data\x_stage1_e1x\out'
m = json.load(open(D + r'\DATA_MANIFEST.json'))['files']
want = sys.argv[1]  # 'cxn' (stages 2/3) or 's1'
lim = int(sys.argv[2])
fs = [k for k, v in m.items() if v['split'] == 'train' and ((want == 'cxn' and (2 in v['stages'] or 3 in v['stages'])) or (want == 's3' and 3 in v['stages']) or (want == 's1' and v['stages'] == [1]))]
random.Random(0).shuffle(fs); fs = fs[:lim]
types = collections.Counter(); tr = collections.Counter(); gaps = []; upm = []; secs = 0; nfile = 0
for f in fs:
    z = np.load(os.path.join(D, f), allow_pickle=True)
    if str(z['side']) != 'USA': continue
    typ = z['type']
    keep = I.keep_rows(z, typ)
    if isinstance(keep, tuple): keep = keep[0]
    keep = keep & ~I.repeat_rows(z, typ, keep)     # training view: re-clicks of the same order within 1 s dropped
    units = I.units_of(z)
    idx = [i for i in np.nonzero(keep)[0] if typ[i] != I.OT['noop']]
    if not idx: continue
    nfile += 1; secs += (z['frame'][idx[-1]] - z['frame'][idx[0]]) / 60
    names = [S.ORDERS[typ[i]] for i in idx]
    types.update(names)
    for a, b, ia, ib in zip(names, names[1:], idx, idx[1:]):
        tr[(a == 'move', b == 'move')] += 1
        if a == 'move' and b == 'move': gaps.append((z["frame"][ib] - z["frame"][ia]) / 60)
    for i, nme in zip(idx, names):
        if nme == 'move':
            u = units[i]; upm.append(int(((u >= 0) & (u < z['ent_n'][i])).sum()))
N = sum(types.values())
print(want, 'files', nfile, 'kept non-noop', N, 'orders/min %.1f' % (N / secs * 60))
print(' type share:', ', '.join(f"{k} {v/N:.3f}" for k, v in types.most_common(12)))
pmm = tr[(True, True)] / (tr[(True, True)] + tr[(True, False)]); pnm = tr[(False, True)] / (tr[(False, True)] + tr[(False, False)])
print(f' P(move|prev move) {pmm:.3f}  P(move|prev other) {pnm:.3f}')
gaps.sort(); print(' move->move gap s: p10 %.2f p50 %.2f p90 %.2f' % (gaps[len(gaps)//10], gaps[len(gaps)//2], gaps[9*len(gaps)//10]))
a = np.array(upm); print(' units per move mean %.2f, single-unit share %.2f' % (a.mean(), (a == 1).mean()))
