#!/usr/bin/env bash
# Attribution: shuffle one slot column at a time on ATAGAT, to find out which column the
# endpoint actually comes from.
#
# The all-shuffled run attributes +0.662 to CP and +0.695 to LRR-CT. Those cannot both be
# findings: the bias-matched pair MI between them is +0.941, and under the causal
# factorisation CP cannot see LRR-CT, so CP has nothing to condition on that explains its
# share. If CP's contribution appears when only LRR-CT is shuffled, it belongs to the pair
# and not to CP.
#
# LRRv is included because its seed sd on the all-shuffled real run was 1.0104, larger
# than the whole reported effect, and nothing yet says whether that is signal or variance.
set -euo pipefail
B="$1"; RUN="$2"; SEEDS="${3:-0 1 2}"; STEPS="${4:-300}"; WORKERS="${5:-3}"
cd /home/ubuntu
export DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1
python3 -m venv venv
venv/bin/pip install -q --upgrade "pip==24.2"
venv/bin/pip install -q "torch==2.5.1" "numpy==1.26.4"
aws s3 sync "s3://$B/lamprey/" work/ --quiet --exclude "out*/*" --exclude "runs/*" \
  --exclude "tok.inj0.*" --exclude "tok.argmax_median.tsv" --exclude "tok.synthetic*.tsv" \
  --exclude "tok.pos0.*" --exclude "tok.synth.dd.nosub.tsv"

echo "== smoke test $(date -u)"
mkdir -p out/_smoke
if ! ( cd work && ../venv/bin/python -m vlrtools.run_matrix --tokens tok.real.dd.nosub.tsv \
        --out-dir ../out/_smoke --folds ATAGAT --seeds 0 --steps 40 --workers 1 \
        --shuffle-slots CP ); then
  echo "SMOKE FAILED"; aws s3 cp /var/log/lamprey.log "s3://$B/lamprey/runs/$RUN/log.txt" || true
  exit 1
fi

for SLOT in CP LRR-CT LRRv; do
  echo "== only $SLOT shuffled $(date -u)"
  ( cd work && ../venv/bin/python -m vlrtools.run_matrix --tokens tok.real.dd.nosub.tsv \
      --out-dir "../out/only_$SLOT" --folds ATAGAT --seeds "$SEEDS" --steps "$STEPS" \
      --workers "$WORKERS" --shuffle-slots "$SLOT" )
  aws s3 sync out/ "s3://$B/lamprey/runs/$RUN/out/" --quiet
done

# boot.sh.tftpl's finish() shuts down only when this file exists, and otherwise holds the
# instance for the killswitch so a failed upload does not lose the volume. A job that ends
# without writing it therefore runs to completion and then bills until the killswitch,
# which is what this script did on its first run.
for attempt in 1 2 3; do
  aws s3 sync out "s3://$B/lamprey/runs/$RUN/out/" --quiet && \
    [ "$(find out -name '*.json'|wc -l|tr -d ' ')" = "$(aws s3 ls s3://$B/lamprey/runs/$RUN/out/ --recursive|grep -c '\.json$')" ] && \
    { echo ok > /home/ubuntu/UPLOAD_OK; break; }
  sleep 20
done
echo "== done $(date -u)"
