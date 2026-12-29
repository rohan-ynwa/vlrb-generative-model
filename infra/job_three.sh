#!/usr/bin/env bash
# The three pending GPU questions, none of which depends on the per-fold vocabularies.
#
# A. LENGTH-NEUTRALISED REFIT. The model-free CP->LRR-CT effect is 93.1% a length channel:
#    a token's cluster id determines its own amino-acid length, because cluster() indexes
#    candidates by length, so 846 of 847 LRR-CT tokens sit at exactly one length. CP and
#    LRR-CT together are 50.2% of the fitted raw gain, so if that carries over, roughly
#    1.3 of 2.81 raw bits is the same artefact. Permuting LRR-CT only within its own
#    length class measures what is left. This converts an extrapolation across estimators
#    into a measurement.
#
# B. ATTRIBUTION AT 3,000 STEPS. The existing single-column arms ran at 300 steps and are
#    incoherent: two single-slot deltas exceed the all-slot delta, which cannot happen for
#    a well-behaved measure, and only_LRRv's seeds span -0.994 to +0.734. They carry no
#    information and must be rerun at the budget the headline uses.
#
# C. LONGER BUDGET, FIVE SEEDS. +2.1665 and the 1.148 recovery slope were both measured at
#    3,000 steps with three seeds, and training loss was still descending there. Six
#    thousand steps with five seeds says whether either has settled.
set -euo pipefail
B="$1"; RUN="$2"; SEEDS="${3:-0 1 2}"; STEPS="${4:-3000}"; WORKERS="${5:-3}"
cd /home/ubuntu
export DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1
python3 -m venv venv
venv/bin/pip install -q --upgrade "pip==24.2"
venv/bin/pip install -q "torch==2.5.1" "numpy==1.26.4"
aws s3 sync "s3://$B/lamprey/" work/ --quiet --exclude "out*/*" --exclude "runs/*" \
  --exclude "tok.inj0.*" --exclude "tok.pos0.*" --exclude "tok.ct*" \
  --exclude "tok.synthetic*.tsv" --exclude "tok.argmax_median.tsv" \
  --exclude "tok.synth.dd.nosub.tsv"

echo "== smoke $(date -u)"
mkdir -p out/_smoke
if ! ( cd work && ../venv/bin/python -m vlrtools.run_matrix --tokens tok.real.dd.nosub.tsv \
        --out-dir ../out/_smoke --folds ATAGAT --seeds 0 --steps 40 --workers 1 \
        --strata-json strata_lrrct_length.json ); then
  echo "SMOKE FAILED"; exit 1
fi

# A. length-neutralised, and the unstratified arm beside it at the same budget so the
#    difference is a difference of one thing
echo "== A1 length-neutralised LRR-CT, $STEPS steps $(date -u)"
( cd work && ../venv/bin/python -m vlrtools.run_matrix --tokens tok.real.dd.nosub.tsv \
    --out-dir ../out/A_len_neutral --folds ATAGAT --seeds "$SEEDS" --steps "$STEPS" \
    --workers "$WORKERS" --strata-json strata_lrrct_length.json )
aws s3 sync out/ "s3://$B/lamprey/runs/$RUN/out/" --quiet

# B. attribution, one column at a time, at the headline budget
for SLOT in CP LRR-CT LRRv; do
  echo "== B only $SLOT shuffled, $STEPS steps $(date -u)"
  ( cd work && ../venv/bin/python -m vlrtools.run_matrix --tokens tok.real.dd.nosub.tsv \
      --out-dir "../out/B_only_$SLOT" --folds ATAGAT --seeds "$SEEDS" --steps "$STEPS" \
      --workers "$WORKERS" --shuffle-slots "$SLOT" )
  aws s3 sync out/ "s3://$B/lamprey/runs/$RUN/out/" --quiet
done

# C. double the budget, five seeds, plus the matched floor at the same budget
echo "== C 6000 steps, five seeds $(date -u)"
( cd work && ../venv/bin/python -m vlrtools.run_matrix --tokens tok.real.dd.nosub.tsv \
    --out-dir ../out/C_6000 --folds ATAGAT --seeds "0 1 2 3 4" --steps 6000 \
    --workers "$WORKERS" )
aws s3 sync out/ "s3://$B/lamprey/runs/$RUN/out/" --quiet
echo "== C floor at 6000 steps $(date -u)"
( cd work && ../venv/bin/python -m vlrtools.run_matrix --tokens tok.synth.base.tsv \
    --out-dir ../out/C_6000_floor --folds ATAGAT --seeds "0 1 2 3 4" --steps 6000 \
    --workers "$WORKERS" )

for attempt in 1 2 3; do
  aws s3 sync out "s3://$B/lamprey/runs/$RUN/out/" --quiet && \
    [ "$(find out -name '*.json'|wc -l|tr -d ' ')" = "$(aws s3 ls s3://$B/lamprey/runs/$RUN/out/ --recursive|grep -c '\.json$')" ] && \
    { echo ok > /home/ubuntu/UPLOAD_OK; break; }
  sleep 20
done
echo "== done $(date -u)"
