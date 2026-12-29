#!/usr/bin/env bash
# The positive-control ladder: four injection rungs, measuring the RECOVERY CURVE.
#
# The artefact floor alone cannot distinguish "the pipeline manufactures nothing" from
# "the estimator sees nothing at all, including real signal". The ladder injects a known
# dependence between LRR1 and CP at four strengths and asks whether the recovered delta
# tracks the injected mutual information. Without that curve the real number has no scale
# to be read against.
#
# The rungs are tok.pos0.{22,46,52,78}, built on tok.synth.base.tsv. Measured: that base
# and tok.real.dd.nosub.tsv are both free of WITHIN-animal repeats, so the ladder carries
# the real run's clonal configuration. Neither is free of cross-animal repeats: 28.7% and
# 39.5% of items share an exact token sequence with another animal. Those are exactly the
# items drop_public removes from evaluation, so they cannot be memorised into the
# held-out score. The alternative inj0 corpora sit at the clone-replicated 974,254-item
# configuration, which is why they were not used.
#
# Arms are matched on STEPS, not epochs: the rungs and the real corpus differ in size and
# epoch-matching undertrains whichever arm has less data.
set -euo pipefail
B="$1"; RUN="$2"; SEEDS="${3:-0 1}"; STEPS="${4:-300}"; WORKERS="${5:-3}"
CORPORA="${6:-tok.pos0.22.tsv tok.pos0.46.tsv tok.pos0.52.tsv tok.pos0.78.tsv}"
cd /home/ubuntu
export DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1

echo "== environment $(date -u)"
python3 -m venv venv
venv/bin/pip install -q --upgrade "pip==24.2"
venv/bin/pip install -q "torch==2.5.1" "numpy==1.26.4" --index-url https://download.pytorch.org/whl/cu121 2>/dev/null \
  || venv/bin/pip install -q "torch==2.5.1" "numpy==1.26.4"
venv/bin/python -c "import torch;assert torch.cuda.is_available();print('torch',torch.__version__,torch.cuda.get_device_name(0))"

echo "== inputs $(date -u)"
# only the ladder's own inputs: the inj0 and full-library corpora are ~1GB and unused here
aws s3 sync "s3://$B/lamprey/" work/ --quiet --exclude "out*/*" --exclude "runs/*" \
  --exclude "tok.inj0.*" --exclude "tok.argmax_median.tsv" --exclude "tok.synthetic*.tsv" \
  --exclude "tok.synth.dd.nosub.tsv" --exclude "tok.real.dd.nosub.tsv"

# One cell first, on the smallest corpus. Four runs in a row died on the first cell of a
# matrix: a CUDA init before fork, an int32 index into gather, an OOM from an oversized
# batch, and an unbounded permutation enumeration. Each cost a full launch cycle. Fail here.
echo "== smoke test $(date -u)"
mkdir -p out/_smoke
if ! ( cd work && ../venv/bin/python -m vlrtools.run_matrix --tokens tok.pos0.22.tsv \
        --out-dir ../out/_smoke --folds ATAGAT --seeds 0 --steps 40 --workers 1 ); then
  echo "FATAL: smoke test failed, not starting the ladder"
  aws s3 cp /var/log/lamprey.log "s3://$B/lamprey/runs/$RUN/log.txt" || true
  exit 9
fi
aws s3 sync out "s3://$B/lamprey/runs/$RUN/out/" --quiet || true
echo "== smoke test passed $(date -u)"

for C in $CORPORA; do
  [ -f "work/$C" ] || { echo "MISSING $C"; continue; }
  TAG="${C%.tsv}"
  echo "== rung $C $(date -u)"
  mkdir -p "out/$TAG"
  ( cd work && ../venv/bin/python -m vlrtools.run_matrix --tokens "$C" \
      --out-dir "../out/$TAG" --seeds "$SEEDS" --steps "$STEPS" --workers "$WORKERS" ) \
    || echo "rung $C FAILED"
  aws s3 sync out "s3://$B/lamprey/runs/$RUN/out/" --quiet || true
done

echo "== verifying upload $(date -u)"
for attempt in 1 2 3 4 5; do
  if aws s3 sync out "s3://$B/lamprey/runs/$RUN/out/" --quiet; then
    want=$(find out -name '*.json' | wc -l | tr -d ' ')
    got=$(aws s3 ls "s3://$B/lamprey/runs/$RUN/out/" --recursive | grep -c '\.json$' || echo 0)
    echo "local json=$want  remote json=$got"
    [ "$want" = "$got" ] && { echo "UPLOAD VERIFIED"; echo ok > /home/ubuntu/UPLOAD_OK; break; }
  fi
  echo "upload attempt $attempt did not verify; retrying"; sleep 20
done
echo "== done $(date -u)"
