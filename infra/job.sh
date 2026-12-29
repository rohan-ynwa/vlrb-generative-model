#!/usr/bin/env bash
# One process, corpus loaded once, folds in parallel. Results are RUN-SCOPED: a previous
# run's cells must never merge into this one's matrix.
set -euo pipefail
B="$1"; RUN="$2"; SEEDS="${3:-0 1}"; STEPS="${4:-300}"; WORKERS="${5:-3}"
cd /home/ubuntu
export DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1

echo "== environment $(date -u)"
python3 -m venv venv
venv/bin/pip install -q --upgrade "pip==24.2"
venv/bin/pip install -q "torch==2.5.1" "numpy==1.26.4" --index-url https://download.pytorch.org/whl/cu121 2>/dev/null \
  || venv/bin/pip install -q "torch==2.5.1" "numpy==1.26.4"
venv/bin/python -c "import torch;assert torch.cuda.is_available();print('torch',torch.__version__,torch.cuda.get_device_name(0))"

echo "== inputs $(date -u)"
aws s3 sync "s3://$B/lamprey/" work/ --quiet --exclude "out*/*" --exclude "runs/*"

# One cell first, on the smallest corpus. Three runs in a row died on the first cell of a
# 72-cell matrix: a CUDA init before fork, an int32 index into gather, and an OOM from an
# oversized batch. Each cost a full launch cycle to discover. Fail here instead.
echo "== smoke test $(date -u)"
mkdir -p out/_smoke
if ! ( cd work && ../venv/bin/python -m vlrtools.run_matrix --tokens tok.synth.dd.nosub.tsv \
        --out-dir ../out/_smoke --folds ATAAAT --seeds 0 --steps 40 --workers 1 ); then
  echo "FATAL: smoke test failed, not starting the matrix"
  aws s3 cp /var/log/lamprey.log "s3://$B/lamprey/runs/$RUN/log.txt" || true
  exit 9
fi
echo "== smoke test passed $(date -u)"

# every corpus in the ladder: three floor configurations and three injection levels
CORPORA="tok.synthetic.tsv tok.synthetic.dedup.tsv tok.synth.dd.nosub.tsv tok.inj0.22.tsv tok.inj0.46.tsv tok.inj0.78.tsv"
for C in $CORPORA; do
  [ -f "work/$C" ] || { echo "MISSING $C"; continue; }
  TAG="${C%.tsv}"
  echo "== corpus $C $(date -u)"
  mkdir -p "out/$TAG"
  ( cd work && ../venv/bin/python -m vlrtools.run_matrix --tokens "$C" \
      --out-dir "../out/$TAG" --seeds "$SEEDS" --steps "$STEPS" --workers "$WORKERS" ) || echo "corpus $C FAILED"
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
