#!/usr/bin/env bash
# Stage two, launched only if the control ladder cleared its floor. Real data, with the
# two implemented fixes (deduplicated, sub-span slot removed), on ATAGAT ONLY.
#
# ATAGAT is the single fold whose test animal was excluded when the vocabulary was
# clustered, so it is the only fold currently free of the vocabulary leak. The other five
# need per-fold vocabularies, which are not built yet. One clean fold is a real number;
# six contaminated ones are not.
set -euo pipefail
B="$1"; RUN="$2"; SEEDS="${3:-0 1 2}"; STEPS="${4:-600}"
cd /home/ubuntu
export DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1
python3 -m venv venv
venv/bin/pip install -q --upgrade "pip==24.2"
venv/bin/pip install -q "torch==2.5.1" "numpy==1.26.4"
aws s3 sync "s3://$B/lamprey/" work/ --quiet --exclude "out*/*" --exclude "runs/*" \
  --exclude "tok.inj0.*" --exclude "tok.argmax_median.tsv" --exclude "tok.synthetic*.tsv" \
  --exclude "tok.pos0.*" --exclude "tok.synth.dd.nosub.tsv"

# One cell first. Five runs in a row died on the first cell of a matrix; the last one was
# an unbounded permutation enumeration on this very corpus, which burned three hours for
# zero cells. Fail here instead, on two seeds' worth of time rather than three hours.
echo "== smoke test $(date -u)"
mkdir -p out/_smoke
if ! ( cd work && ../venv/bin/python -m vlrtools.run_matrix --tokens tok.real.dd.nosub.tsv \
        --out-dir ../out/_smoke --folds ATAGAT --seeds 0 --steps 40 --workers 1 ); then
  echo "FATAL: smoke test failed, not starting the real run"
  aws s3 cp /var/log/lamprey.log "s3://$B/lamprey/runs/$RUN/log.txt" || true
  exit 9
fi
aws s3 sync out "s3://$B/lamprey/runs/$RUN/out/" --quiet || true
echo "== smoke test passed $(date -u)"
# The artefact floor at the SAME budget, on the SAME instance, before the real number.
# tok.synth.base has zero dependence by construction and shares the real corpus's
# no-within-animal-repeat configuration. Without this the floor and the real number sit
# at different budgets on different corpora and cannot be subtracted.
echo "== floor tok.synth.base.tsv at $STEPS steps $(date -u)"
mkdir -p out/floor_synth.base
( cd work && ../venv/bin/python -m vlrtools.run_matrix --tokens tok.synth.base.tsv \
    --out-dir ../out/floor_synth.base --seeds "$SEEDS" --steps "$STEPS" --workers 3 ) \
  || echo "floor rung FAILED"
aws s3 sync out "s3://$B/lamprey/runs/$RUN/out/" --quiet || true

echo "== real ATAGAT at $STEPS steps $(date -u)"
mkdir -p out/real_ATAGAT
( cd work && ../venv/bin/python -m vlrtools.run_matrix --tokens tok.real.dd.nosub.tsv \
    --out-dir ../out/real_ATAGAT --folds ATAGAT --seeds "$SEEDS" --steps "$STEPS" --workers 3 )
for attempt in 1 2 3; do
  aws s3 sync out "s3://$B/lamprey/runs/$RUN/out/" --quiet && \
    [ "$(find out -name '*.json'|wc -l|tr -d ' ')" = "$(aws s3 ls s3://$B/lamprey/runs/$RUN/out/ --recursive|grep -c '\.json$')" ] && \
    { echo ok > /home/ubuntu/UPLOAD_OK; break; }
  sleep 20
done
echo "== done $(date -u)"
