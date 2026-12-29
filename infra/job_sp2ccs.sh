#!/usr/bin/env bash
# Get usable consensus reads for the second species, by whatever route works.
#
# The deposit is raw SUBREADS (library name says subreads.bam), ~10-15% error, and module
# segmentation matches 24-residue LRR motifs so it cannot run on that. Consensus is
# required first. Three routes, tried in order, because which one is available is an
# empirical question:
#
#   1. sam-dump to BAM, then pbccs. Needs pulse metrics, which the normalized .sra may
#      have stripped. Fastest and most correct if it works.
#   2. fastq-dump --origfmt to recover PacBio movie/zmw/start_end names, then group passes
#      by ZMW and take a per-ZMW consensus ourselves.
#   3. If neither recovers ZMW identity, report that and stop. Length-based selection of
#      one subread per molecule is NOT consensus and would carry the error rate forward.
#
# Reporting which route worked matters as much as the reads: it determines what the
# second-species result can claim.
set -euo pipefail
B="$1"; RUN="$2"
cd /home/ubuntu
export DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1
mkdir -p out
sudo apt-get update -qq >/dev/null 2>&1 || true

wget -q https://ftp-trace.ncbi.nlm.nih.gov/sra/sdk/current/sratoolkit.current-ubuntu64.tar.gz
tar -xzf sratoolkit.current-ubuntu64.tar.gz
export PATH="$PWD/$(ls -d sratoolkit*/ | head -1)bin:$PATH"
vdb-config --restore-defaults >/dev/null 2>&1 || true

echo "== prefetch SRR37499849 (10.9 GB, in-region) $(date -u)"
timeout 60m prefetch --max-size 50G SRR37499849 2>&1 | tail -3
ls -la SRR37499849/ 2>/dev/null | head -4

echo "== ROUTE 1: sam-dump -> BAM, check for PacBio pulse tags $(date -u)"
timeout 30m sam-dump --output-file out/sp2.sam SRR37499849 2>&1 | tail -2 || echo "  sam-dump failed"
if [ -s out/sp2.sam ]; then
  head -200 out/sp2.sam | grep -oE '\b(np|rq|sn|pw|ip|zm):[A-Za-z]:' | sort -u | tr '\n' ' ' > out/route1_tags.txt
  echo "  PacBio tags present: $(cat out/route1_tags.txt)"
  head -3 out/sp2.sam | cut -c1-100
fi

echo "== ROUTE 2: fastq-dump --origfmt, recover ZMW names $(date -u)"
timeout 45m fastq-dump --origfmt --stdout -X 200000 SRR37499849 2>/dev/null | head -4 > out/route2_names.txt || true
echo "  first record:"; head -1 out/route2_names.txt
if grep -qE '/[0-9]+/[0-9]+_[0-9]+' out/route2_names.txt; then
  echo "  ZMW NAMES RECOVERED -> per-ZMW consensus is possible"
  echo "zmw_recovered" > out/route.txt
else
  echo "  ZMW names NOT recovered"
  echo "zmw_lost" > out/route.txt
fi

aws s3 sync out/ "s3://$B/lamprey2/$RUN/" --quiet
for attempt in 1 2 3; do
  aws s3 sync out "s3://$B/lamprey2/$RUN/" --quiet && { echo ok > /home/ubuntu/UPLOAD_OK; break; }
  sleep 20
done
echo "== done $(date -u)"
