#!/usr/bin/env bash
# The fitted estimator on the CLONE-REPLICATED null, at the real run's own budget.
#
# Two null constructions have been measured and never crossed. The model-free estimator
# reports -0.9287 on the clone-replicated synthetic and the fitted estimator reports
# -0.0056 to +0.0656 on the deduplicated one, but the fitted numbers on the clone
# corpus come from 207-1,161 step runs, not from 3,000. So nothing establishes whether
# the fitted estimator is clone-biased at the budget the real result was taken at.
#
# If it returns near zero here, the methods claim becomes: clonal structure biases the
# model-free estimator and not the fitted one. If it returns a large bias, +2.10 is not
# safe and that has to be known before anything is written.
set -euo pipefail
B="$1"; RUN="$2"; SEEDS="${3:-0 1 2}"; STEPS="${4:-3000}"; WORKERS="${5:-3}"
cd /home/ubuntu
export DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1
python3 -m venv venv
venv/bin/pip install -q --upgrade "pip==24.2"
venv/bin/pip install -q "torch==2.5.1" "numpy==1.26.4"
aws s3 sync "s3://$B/lamprey/" work/ --quiet --exclude "out*/*" --exclude "runs/*" \
  --exclude "tok.inj0.*" --exclude "tok.pos0.*" --exclude "tok.ct*" \
  --exclude "tok.argmax_median.tsv" --exclude "tok.synthetic.dedup.tsv"

echo "== smoke $(date -u)"
mkdir -p out/_smoke
if ! ( cd work && ../venv/bin/python -m vlrtools.run_matrix --tokens tok.synthetic.tsv \
        --out-dir ../out/_smoke --folds ATAGAT --seeds 0 --steps 40 --workers 1 ); then
  echo "SMOKE FAILED"; exit 1
fi

echo "== clone-replicated null, ATAGAT, $STEPS steps $(date -u)"
( cd work && ../venv/bin/python -m vlrtools.run_matrix --tokens tok.synthetic.tsv \
    --out-dir ../out/clone_null --folds ATAGAT --seeds "$SEEDS" --steps "$STEPS" \
    --workers "$WORKERS" )
aws s3 sync out/ "s3://$B/lamprey/runs/$RUN/out/" --quiet

for attempt in 1 2 3; do
  aws s3 sync out "s3://$B/lamprey/runs/$RUN/out/" --quiet && \
    [ "$(find out -name '*.json'|wc -l|tr -d ' ')" = "$(aws s3 ls s3://$B/lamprey/runs/$RUN/out/ --recursive|grep -c '\.json$')" ] && \
    { echo ok > /home/ubuntu/UPLOAD_OK; break; }
  sleep 20
done
echo "== done $(date -u)"
