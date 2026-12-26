import json,collections,statistics as S
R=collections.defaultdict(list)
for l in open('simc.jsonl'):
  o=json.loads(l)
  for m,q in o['r'].items():
    if isinstance(q,dict):R[o['law'],m].append((q['raw'][0],q['cal'][0],q['acc'],q['b']))
    else:R['fail',m].append((0,0,0,0))
for k in sorted(R):print(k,len(R[k]),[round(S.mean(c),3) for c in zip(*R[k])][:3],'median b',S.median(x[3] for x in R[k]))
