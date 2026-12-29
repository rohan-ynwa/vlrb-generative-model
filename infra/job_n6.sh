#!/usr/bin/env bash
# The fitted endpoint on all six animals, each scored under its OWN vocabulary.
#
# Every fitted number so far is ATAGAT alone, because the single vocabulary was clustered
# on four animals and only ATAGAT and ATTAAT were excluded from it. The other four folds
# had their test animal inside the clustering set, which inflates the real arm. So the
# model endpoint has had no cross-animal replication at all, while the model-free endpoint
# has six donors. That is the largest weakness in the fitted result and it is unrelated to
# annotation.
#
# Six vocabularies were rebuilt, one per fold, each clustered only on that fold's five
# training animals, with the held-out animal's strings assigned to an existing cluster at
# the selection threshold rather than dropped to OOV on an exact-match miss. Emitted OOV
# fell from 4-7% of rows to 0.015-0.033%.
#
# Each fold therefore needs its own corpus, and a fold must only ever be scored against the
# vocabulary that excluded it. Mixing them would reintroduce exactly the leak this fixes.
set -euo pipefail
B="$1"; RUN="$2"; SEEDS="${3:-0 1 2}"; STEPS="${4:-3000}"; WORKERS="${5:-3}"
cd /home/ubuntu
export DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1
python3 -m venv venv
venv/bin/pip install -q --upgrade "pip==24.2"
venv/bin/pip install -q "torch==2.5.1" "numpy==1.26.4"
aws s3 sync "s3://$B/lamprey/vocab6/" work/ --quiet
aws s3 sync "s3://$B/lamprey/vlrtools/" work/vlrtools/ --quiet

echo "== smoke $(date -u)"
mkdir -p out/_smoke
if ! ( cd work && ../venv/bin/python -m vlrtools.run_matrix --tokens corpus.ATAGAT.tsv \
        --out-dir ../out/_smoke --folds ATAGAT --seeds 0 --steps 40 --workers 1 ); then
  echo "SMOKE FAILED"; exit 1
fi

for H in ATAAAT ATACAT ATAGAT ATATAT ATTAAT ATTTAT; do
  echo "== fold $H under its own vocabulary, $STEPS steps $(date -u)"
  ( cd work && ../venv/bin/python -m vlrtools.run_matrix --tokens "corpus.$H.tsv" \
      --out-dir "../out/fold_$H" --folds "$H" --seeds "$SEEDS" --steps "$STEPS" \
      --workers "$WORKERS" )
  aws s3 sync out/ "s3://$B/lamprey/runs/$RUN/out/" --quiet
done

for attempt in 1 2 3; do
  aws s3 sync out "s3://$B/lamprey/runs/$RUN/out/" --quiet && \
    [ "$(find out -name '*.json'|wc -l|tr -d ' ')" = "$(aws s3 ls s3://$B/lamprey/runs/$RUN/out/ --recursive|grep -c '\.json$')" ] && \
    { echo ok > /home/ubuntu/UPLOAD_OK; break; }
  sleep 20
done
echo "== done $(date -u)"
