#!/usr/bin/env bash
# Re-fetch the original reads and keep the premature-stop sequences this time.
#
# Stage 1 dropped 68,994 premature-stop sequences and wrote only the survivors, so the
# generation proxy is not on disk. call_receptors already has --keep-premature-stop; only
# the reads are missing.
#
# Why it matters more than its size suggests: the corpus is expressed, secreted,
# stop-filtered sequence, so generation and selection are confounded and no claim about
# the assembly process itself is supportable. Sequences carrying a premature stop cannot
# have been selected as protein, so they are the closest thing in this dataset to a
# generation-only sample. Measuring adjacent-module dependence in them, against the
# productive sequences, is the only available handle on that confound.
set -euo pipefail
B="$1"; RUN="$2"
cd /home/ubuntu
export DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1
wget -q https://ftp-trace.ncbi.nlm.nih.gov/sra/sdk/current/sratoolkit.current-ubuntu64.tar.gz
tar -xzf sratoolkit.current-ubuntu64.tar.gz
export PATH="$PWD/$(ls -d sratoolkit*/ | head -1)bin:$PATH"
vdb-config --restore-defaults >/dev/null 2>&1 || true
mkdir -p out
echo "== fetching SRR29656293 $(date -u)"
timeout 150m fasterq-dump --threads $(nproc) --outdir . SRR29656293 2>&1 | tail -3 || true
ls -la SRR29656293* 2>/dev/null | head -2
for f in SRR29656293*.fastq; do
  [ -f "$f" ] || continue
  echo "  $(( $(wc -l < "$f") / 4 )) reads"
  gzip -1 -c "$f" > out/SRR29656293.fastq.gz
  break
done
aws s3 sync out/ "s3://$B/lamprey/reads/" --quiet
for attempt in 1 2 3; do
  aws s3 sync out "s3://$B/lamprey/reads/" --quiet && { echo ok > /home/ubuntu/UPLOAD_OK; break; }
  sleep 20
done
echo "== done $(date -u)"
