#!/usr/bin/env bash
# Final step of the generation proxy: tokenize the stop-carrying molecules under the
# vocabulary built from the PRODUCTIVE ones, then compare adjacent-module dependence.
#
# Both sets must share an alphabet or the comparison is meaningless, and build_vocab has
# no "apply an existing vocabulary" mode, so this does it with the same representatives
# and the same threshold the selection rule is stated over, via match_cluster.
#
# The stop-carrying molecules were transcribed but cannot fold, so they are generated
# without having been selected on protein. If their adjacent-module dependence matches the
# productive set, selection on the folded protein is not what produces it.
set -euo pipefail
B="$1"; RUN="$2"
cd /home/ubuntu
export DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1
python3 -m venv venv
venv/bin/pip install -q --upgrade "pip==24.2"
venv/bin/pip install -q "numpy==1.26.4"
aws s3 sync "s3://$B/lamprey/vlrtools/" work/vlrtools/ --quiet
P="s3://$B/lamprey/runs/proxy2-20261228T175843Z/out"
for f in mod_withstops.tsv mod_filtered.tsv voc_shared.tsv; do
  aws s3 cp "$P/$f" work/ --quiet
done
mkdir -p out

cd work && ../venv/bin/python - <<'PY' 2>&1 | tee ../out/proxy_result.txt
import sys, csv, collections, math, statistics as st, json
sys.path.insert(0,'.')
import numpy as np
from vlrtools.build_vocab import representatives, match_cluster

# shared vocabulary, from the productive set
reps_seq={}
with open('voc_shared.tsv') as fh:
    for r in csv.DictReader(fh, delimiter='\t'):
        if r['slot_type']=='LRRv' and r['representative_aa']:
            reps_seq[r['representative_aa']]=int(r['token_id'])
reps=representatives(dict(reps_seq))
print(f"shared LRRv vocabulary: {len(reps_seq)} clusters", flush=True)

productive=set()
with open('mod_filtered.tsv') as fh:
    for r in csv.DictReader(fh, delimiter='\t'): productive.add(r['read_id'])
print(f"productive molecules: {len(productive):,}", flush=True)

# tokenize both under the SAME vocabulary
sets={'productive':collections.defaultdict(list), 'stop_carrying':collections.defaultdict(list)}
animal={}
miss=0; tot=0
with open('mod_withstops.tsv') as fh:
    for r in csv.DictReader(fh, delimiter='\t'):
        if r['slot_type']!='LRRv': continue
        tot+=1
        c=match_cluster(reps, r['aa_seq'], 0.75)
        if c is None: miss+=1; continue
        which='productive' if r['read_id'] in productive else 'stop_carrying'
        sets[which][r['read_id']].append((int(r['slot_index']), c))
        animal[r['read_id']]=r['animal_bc']
print(f"LRRv modules tokenized: {tot-miss:,} of {tot:,} ({miss/tot:.2%} unmatched)", flush=True)
for k,v in sets.items(): print(f"  {k}: {len(v):,} molecules with LRRv", flush=True)

def mi(p):
    j=collections.Counter(p); n=sum(j.values())
    if n<2: return None
    a=collections.Counter(); b=collections.Counter()
    for (x,y),c in j.items(): a[x]+=c; b[y]+=c
    return sum(c/n*math.log2((c/n)/((a[x]/n)*(b[y]/n))) for (x,y),c in j.items())

print(f"\n{'set':16}{'excess':>10}{'SE':>8}{'t':>7}{'donors':>9}{'pairs':>12}", flush=True)
out={}
for name, mol in sets.items():
    for k in mol: mol[k].sort()
    per=[]; tot_p=0
    for a in sorted(set(animal.values())):
        byk=collections.defaultdict(list)
        for rid,toks in mol.items():
            if animal.get(rid)!=a: continue
            v=[t for _,t in toks]
            if len(v)>=2: byk[len(v)] += [(v[i],v[i+1]) for i in range(len(v)-1)]
        num=den=0
        for K,pairs in byk.items():
            if len(pairs)<200: continue
            real=mi(pairs)
            x=np.array([q[0] for q in pairs]); y=np.array([q[1] for q in pairs])
            null=st.mean(mi(list(zip(x,np.random.default_rng(s).permutation(y)))) for s in range(5))
            num+=(real-null)*len(pairs); den+=len(pairs)
        if den: per.append(num/den); tot_p+=den
    if len(per)>=2:
        m=st.mean(per); se=st.stdev(per)/len(per)**.5
        out[name]={"mean":m,"se":se,"donors":len(per),"pairs":tot_p}
        print(f"{name:16}{m:>+10.4f}{se:>8.4f}{m/se:>7.2f}{sum(1 for p in per if p>0)}/{len(per):<7}{tot_p:>12,}", flush=True)
json.dump(out, open('../out/proxy_result.json','w'), indent=1)
PY
cd /home/ubuntu
for attempt in 1 2 3; do
  aws s3 sync out "s3://$B/lamprey/runs/$RUN/out/" --quiet && { echo ok > /home/ubuntu/UPLOAD_OK; break; }
  sleep 20
done
echo "== done $(date -u)"
