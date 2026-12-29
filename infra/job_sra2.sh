#!/usr/bin/env bash
# Fetch and CCS the second-species run, so a replication attempt starts from reads.
#
# PRJNA1433228, Lethenteron camtschaticum (Japanese lamprey), released 2026-09-01.
# SRR37499849 is the VLRB-POSITIVE sort, 24.3M subreads / 42.8 Gbp / 10.4 GB.
# SRR37499848 is the VLRB-NEGATIVE sort and is a built-in control on the tokenizer:
# whatever the annotator calls in there is a false positive by construction.
#
# This job only gets reads ready. It does NOT attempt the analysis, because stage 1
# demultiplexes on a TAT+6nt barcode against six SEA lamprey barcodes and this library
# is one BioSample per sort with different primers, so call_receptors needs a port that
# has to be written awake.
#
# A subsample suffices: tens of thousands of full-length VLRB transcripts replicates the
# phenomenon, and a BioSample per sort means no donor statistics are possible anyway, so
# this replicates sign and generality, never magnitude.
set -euo pipefail
B="$1"; RUN="$2"; MAXGB="${3:-20}"
cd /home/ubuntu
export DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1
sudo apt-get update -qq && sudo apt-get install -y -qq wget >/dev/null 2>&1 || true

# SRA toolkit, for the .1 archive format these runs are stored in
wget -q https://ftp-trace.ncbi.nlm.nih.gov/sra/sdk/current/sratoolkit.current-ubuntu64.tar.gz
tar -xzf sratoolkit.current-ubuntu64.tar.gz
export PATH="$PWD/$(ls -d sratoolkit*/ | head -1)bin:$PATH"
vdb-config --restore-defaults >/dev/null 2>&1 || true
which fasterq-dump || { echo "TOOLKIT FAILED"; exit 1; }

mkdir -p out
for ACC in SRR37499849 SRR37499848; do   # positive sort, then the negative-sort control
  echo "== $ACC $(date -u)"
  # cap the pull; we need a subsample, not the library
  timeout 90m fasterq-dump --threads $(nproc) --split-files --concatenate-reads \
      --outdir . "$ACC" 2>&1 | tail -3 || echo "  fasterq-dump returned nonzero for $ACC"
  ls -la ${ACC}* 2>/dev/null | head -3
  for f in ${ACC}*.fastq; do
    [ -f "$f" ] || continue
    # 4 lines per FASTQ record, so take a multiple of 4. head -c on a BYTE count
    # cannot land on a record boundary and produced an unusable file on the first run.
    head -n $((2000000*4)) "$f" > "out/${ACC}.subsample.fastq"
    n=$(( $(wc -l < "out/${ACC}.subsample.fastq") / 4 ))
    echo "  $ACC: $n reads in subsample"
    [ "$n" -gt 1000 ] || echo "  SUBSAMPLE EMPTY for $ACC -- not deleting source"
    gzip -1 "out/${ACC}.subsample.fastq"
    [ "$n" -gt 1000 ] && rm -f "$f"
    break
  done
  aws s3 sync out/ "s3://$B/lamprey2/$RUN/" --quiet
done
df -h / | tail -1
for attempt in 1 2 3; do
  aws s3 sync out "s3://$B/lamprey2/$RUN/" --quiet && { echo ok > /home/ubuntu/UPLOAD_OK; break; }
  sleep 20
done
echo "== done $(date -u)"
