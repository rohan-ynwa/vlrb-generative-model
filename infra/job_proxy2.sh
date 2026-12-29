#!/usr/bin/env bash
# Adjacent-module dependence in sequences that cannot have been selected as protein.
#
# Stage 1 has already been run both ways. calls_withstops.tsv keeps the 272,531
# premature-stop sequences; calls_filtered.tsv drops them, and the two differ by 69,272
# molecules that pass every other filter. Those molecules were transcribed, so they were
# generated, but they carry a stop upstream of the stalk and cannot fold into a receptor,
# so they cannot have been selected on protein structure.
#
# Segment both, tokenize under ONE shared vocabulary built from the productive sequences
# so the two are measured on the same alphabet, then compare adjacent-LRRv dependence.
# Similar dependence in the stop-carrying set means selection on the folded protein is not
# what produces it, which is the only handle this dataset offers on that confound.
set -euo pipefail
B="$1"; RUN="$2"
cd /home/ubuntu
export DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1
python3 -m venv venv
venv/bin/pip install -q --upgrade "pip==24.2"
venv/bin/pip install -q "numpy==1.26.4"
aws s3 sync "s3://$B/lamprey/vlrtools/" work/vlrtools/ --quiet
aws s3 cp "s3://$B/lamprey/runs/proxy-20261228T140658Z/out/calls_withstops.tsv" work/ --quiet
aws s3 cp "s3://$B/lamprey/runs/proxy-20261228T140658Z/out/calls_filtered.tsv" work/ --quiet
mkdir -p out

for SET in withstops filtered; do
  echo "== segment $SET $(date -u)"
  ( cd work && ../venv/bin/python -m vlrtools.segment_motif \
      --in "calls_$SET.tsv" --out "../out/mod_$SET.tsv" --stats "../out/seg_$SET.json" ) 2>&1 | tail -3
  aws s3 sync out/ "s3://$B/lamprey/runs/$RUN/out/" --quiet
done

echo "== one shared vocabulary, built from the PRODUCTIVE set only $(date -u)"
( cd work && ../venv/bin/python -m vlrtools.build_vocab \
    --modules ../out/mod_filtered.tsv \
    --tokens-out ../out/tok_filtered.tsv --vocab-out ../out/voc_shared.tsv \
    --stats ../out/voc_shared.json \
    --holdout-animal ATAGAT --validation-animal ATTAAT --rule argmax-median ) 2>&1 | tail -3
aws s3 sync out/ "s3://$B/lamprey/runs/$RUN/out/" --quiet

for attempt in 1 2 3; do
  aws s3 sync out "s3://$B/lamprey/runs/$RUN/out/" --quiet && { echo ok > /home/ubuntu/UPLOAD_OK; break; }
  sleep 20
done
echo "== done $(date -u)"
