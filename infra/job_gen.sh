#!/usr/bin/env bash
# Generative closure: fit, checkpoint, sample, and hand the generated repertoire back.
#
# The two endpoints live on different scales. The model-free estimator reports excess
# mutual information between adjacent modules; the fitted estimator reports a
# cross-entropy difference between two arms. Both are positive in all six animals and
# neither can corroborate the other.
#
# So: fit on five animals, checkpoint, sample a repertoire the size of the sixth, and
# bring it home for the MODEL-FREE estimator to score on CPU. If a model trained on five
# individuals reproduces out of sample the dependence an independent estimator measures
# in the sixth, the two instruments are measuring one thing. The MI was never in the loss
# and the held-out animal was never in training.
#
# The shuffled arm is sampled too, as the two-sided control: it was fit to a corpus with
# co-occurrence destroyed, so its generated repertoire should score near zero.
set -euo pipefail
B="$1"; RUN="$2"; SEEDS="${3:-0 1 2}"; STEPS="${4:-3000}"; WORKERS="${5:-3}"
cd /home/ubuntu
export DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1
python3 -m venv venv
venv/bin/pip install -q --upgrade "pip==24.2"
venv/bin/pip install -q "torch==2.5.1" "numpy==1.26.4"
aws s3 sync "s3://$B/lamprey/vocab6/" work/ --quiet
aws s3 sync "s3://$B/lamprey/vlrtools/" work/vlrtools/ --quiet

for H in ATAAAT ATACAT ATAGAT ATATAT ATTAAT ATTTAT; do
  echo "== fit + checkpoint $H $(date -u)"
  ( cd work && ../venv/bin/python -m vlrtools.run_matrix --tokens "corpus.$H.tsv" \
      --out-dir "../out/gen_$H" --folds "$H" --seeds "$SEEDS" --steps "$STEPS" \
      --workers "$WORKERS" --save-models )
  # one sample per arm from the first seed's checkpoint, sized to the held-out animal
  N=$( cd work && ../venv/bin/python -c "
import sys; sys.path.insert(0,'.')
from vlrtools.corpus import load_corpus
print(len(load_corpus('corpus.$H.tsv').subset(['$H'])))" )
  for ARM in real shuffled; do
    CK="../out/gen_$H/model_${H}_seed0_${ARM}.pt"
    [ -f "work/$CK" ] || { echo "  no checkpoint for $ARM"; continue; }
    echo "== sample $H $ARM, n=$N $(date -u)"
    ( cd work && ../venv/bin/python -m vlrtools.sample --checkpoint "$CK" \
        --tokens "corpus.$H.tsv" --out "../out/gen_$H/generated_${ARM}.tsv" \
        --stats "../out/gen_$H/generated_${ARM}.json" --n "$N" --seed 0 )
  done
  aws s3 sync out/ "s3://$B/lamprey/runs/$RUN/out/" --quiet
done

for attempt in 1 2 3; do
  aws s3 sync out "s3://$B/lamprey/runs/$RUN/out/" --quiet && \
    { echo ok > /home/ubuntu/UPLOAD_OK; break; }
  sleep 20
done
echo "== done $(date -u)"
