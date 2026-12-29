#!/usr/bin/env bash
# The generation proxy: measure adjacent-module dependence in sequences that CANNOT have
# been selected as protein.
#
# Every claim in this project scopes to the expressed repertoire, because the corpus is
# secreted, stop-filtered sequence and so generation and selection are confounded. The
# 68,994 sequences carrying a premature stop are the one handle on that: they were
# transcribed and so were generated, but they cannot fold into a receptor and so cannot
# have been selected on protein structure. If adjacent-module dependence is present in
# them at a similar level, selection on the folded protein is not what produces it.
#
# Stage 1 already has --keep-premature-stop. Only the reads were missing, and they are now
# in s3://.../lamprey/reads/.
set -euo pipefail
B="$1"; RUN="$2"
cd /home/ubuntu
export DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1
python3 -m venv venv
venv/bin/pip install -q --upgrade "pip==24.2"
venv/bin/pip install -q "numpy==1.26.4"
aws s3 sync "s3://$B/lamprey/vlrtools/" work/vlrtools/ --quiet
aws s3 cp "s3://$B/lamprey/reads/SRR29656293.fastq.gz" work/ --quiet
# call_receptors reads plain text only
gunzip -f work/SRR29656293.fastq.gz
ls -la work/SRR29656293.fastq
mkdir -p out

echo "== stage 1, KEEPING premature-stop sequences $(date -u)"
( cd work && ../venv/bin/python -m vlrtools.call_receptors \
    --in SRR29656293.fastq --out ../out/calls_withstops.tsv \
    --stats ../out/s1_withstops.json --keep-premature-stop ) 2>&1 | tail -5
aws s3 sync out/ "s3://$B/lamprey/runs/$RUN/out/" --quiet

echo "== stage 1, the registered filter, for a matched comparison $(date -u)"
( cd work && ../venv/bin/python -m vlrtools.call_receptors \
    --in SRR29656293.fastq --out ../out/calls_filtered.tsv \
    --stats ../out/s1_filtered.json ) 2>&1 | tail -5

for attempt in 1 2 3; do
  aws s3 sync out "s3://$B/lamprey/runs/$RUN/out/" --quiet && { echo ok > /home/ubuntu/UPLOAD_OK; break; }
  sleep 20
done
echo "== done $(date -u)"
