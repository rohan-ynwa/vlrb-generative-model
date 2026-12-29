#!/usr/bin/env bash
# ATTAAT, the second fold free of the vocabulary leak, plus a capacity sweep.
#
# The vocabulary was clustered on four groups, excluding ATAGAT AND ATTAAT, so the earlier
# claim that ATAGAT was the only clean fold was wrong. The OOV fingerprint settles it:
# 32.89% of ATAGAT items and 28.78% of ATTAAT items carry an OOV token against 0.00% in the
# other four, which is what exclusion from clustering looks like. So the fitted route has
# n=2, not n=1, and ATTAAT is free.
#
# The model-free estimate for this pair is +0.7419 on ATTAAT against +0.7054 on ATAGAT, so
# there is a prediction to check rather than a number to collect.
#
# Capacity has never been varied in any run: width 256, 4 layers, 4 heads throughout. If
# width moves the endpoint as much as the step budget did, the endpoint is a property of
# the fit and not of the corpus, which has to be known before anything is written up.
set -euo pipefail
B="$1"; RUN="$2"; SEEDS="${3:-0 1 2}"; STEPS="${4:-3000}"; WORKERS="${5:-3}"
cd /home/ubuntu
export DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1
python3 -m venv venv
venv/bin/pip install -q --upgrade "pip==24.2"
venv/bin/pip install -q "torch==2.5.1" "numpy==1.26.4"
aws s3 sync "s3://$B/lamprey/" work/ --quiet --exclude "out*/*" --exclude "runs/*" \
  --exclude "tok.inj0.*" --exclude "tok.argmax_median.tsv" --exclude "tok.synthetic*.tsv" \
  --exclude "tok.pos0.*" --exclude "tok.synth.dd.nosub.tsv" --exclude "tok.ct*"

echo "== smoke test $(date -u)"
mkdir -p out/_smoke
if ! ( cd work && ../venv/bin/python -m vlrtools.run_matrix --tokens tok.real.dd.nosub.tsv \
        --out-dir ../out/_smoke --folds ATTAAT --seeds 0 --steps 40 --workers 1 \
        --shuffle-slots CP ); then
  echo "SMOKE FAILED"; exit 1
fi

# Both clean folds, both single-column shuffles, at the near-converged budget.
for FOLD in ATTAAT ATAGAT; do
  for SLOT in CP LRR-CT; do
    echo "== $FOLD only $SLOT shuffled, $STEPS steps $(date -u)"
    ( cd work && ../venv/bin/python -m vlrtools.run_matrix --tokens tok.real.dd.nosub.tsv \
        --out-dir "../out/${FOLD}_only_${SLOT}" --folds "$FOLD" --seeds "$SEEDS" \
        --steps "$STEPS" --workers "$WORKERS" --shuffle-slots "$SLOT" )
    aws s3 sync out/ "s3://$B/lamprey/runs/$RUN/out/" --quiet
  done
done

# Capacity, on the configuration the finding rests on, with its matched floor.
for W in 128 512; do
  echo "== width $W, ATAGAT only CP shuffled $(date -u)"
  ( cd work && ../venv/bin/python -m vlrtools.run_matrix --tokens tok.real.dd.nosub.tsv \
      --out-dir "../out/width${W}_ATAGAT_only_CP" --folds ATAGAT --seeds "$SEEDS" \
      --steps "$STEPS" --workers "$WORKERS" --shuffle-slots CP --width "$W" )
  echo "== width $W, zero-dependence floor $(date -u)"
  ( cd work && ../venv/bin/python -m vlrtools.run_matrix --tokens tok.synth.base.tsv \
      --out-dir "../out/width${W}_floor" --folds ATAGAT --seeds "$SEEDS" \
      --steps "$STEPS" --workers "$WORKERS" --shuffle-slots CP --width "$W" )
  aws s3 sync out/ "s3://$B/lamprey/runs/$RUN/out/" --quiet
done

# finish() in boot.sh.tftpl shuts down only when this file exists, and otherwise holds the
# instance for the killswitch so a failed upload cannot lose the volume.
for attempt in 1 2 3; do
  aws s3 sync out "s3://$B/lamprey/runs/$RUN/out/" --quiet && \
    [ "$(find out -name '*.json'|wc -l|tr -d ' ')" = "$(aws s3 ls s3://$B/lamprey/runs/$RUN/out/ --recursive|grep -c '\.json$')" ] && \
    { echo ok > /home/ubuntu/UPLOAD_OK; break; }
  sleep 20
done
echo "== done $(date -u)"
