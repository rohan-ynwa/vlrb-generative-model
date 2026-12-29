#!/usr/bin/env bash
# Context-range ablation: how far back does the model actually need to look?
#
# The model-free estimator already gives a decay: +0.6244 at one module's separation,
# +0.1720 at two, +0.0801 at three, null by four. This is the model-side instrument for
# the same quantity. Retrain with visible history truncated to the previous 1, 2, 3, 4 and
# all modules, holding architecture, capacity and step budget fixed so only history varies.
#
# Two independent instruments agreeing on the range is the strongest form this result
# takes, and "the process has memory of about N modules" is a statement about the system
# rather than about the estimator.
set -euo pipefail
B="$1"; RUN="$2"; SEEDS="${3:-0 1 2}"; STEPS="${4:-3000}"; WORKERS="${5:-3}"
cd /home/ubuntu
export DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1
python3 -m venv venv
venv/bin/pip install -q --upgrade "pip==24.2"
venv/bin/pip install -q "torch==2.5.1" "numpy==1.26.4"
aws s3 sync "s3://$B/lamprey/vocab6/" work/ --quiet
aws s3 sync "s3://$B/lamprey/vlrtools/" work/vlrtools/ --quiet

for W in 1 2 3 4 0; do
  echo "== context window $W (0 = unrestricted) $(date -u)"
  ( cd work && ../venv/bin/python -m vlrtools.run_matrix \
      --tokens corpus.ATAGAT.tsv --out-dir "../out/range_w$W" --folds ATAGAT \
      --seeds "$SEEDS" --steps "$STEPS" --workers "$WORKERS" --context "$W" )
  aws s3 sync out/ "s3://$B/lamprey/runs/$RUN/out/" --quiet
done
for attempt in 1 2 3; do
  aws s3 sync out "s3://$B/lamprey/runs/$RUN/out/" --quiet && { echo ok > /home/ubuntu/UPLOAD_OK; break; }
  sleep 20
done
echo "== done $(date -u)"
