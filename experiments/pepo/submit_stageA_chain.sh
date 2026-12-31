#!/usr/bin/env bash
# Submit one Stage A arm:seed to the cluster as a chain of 1 h GPU jobs (-hold_jid), each resuming the previous one's checkpoint.  Run on the MSI.
# Usage: submit_stageA_chain.sh <arm:seed> <links> <sha> <out_tag>
#   <sha>     code copy $D/code/<sha> on the cluster (git archive of the committed pepo.py; QCLIP_GIT_COMMIT=<sha>)
#   <out_tag> outputs in $D/pepo_wf3/stageA/<out_tag>/ (new directory per campaign; never reused for a different config)
# Links: D = 2 arms 6 (3.8 h at 3090 Ti speed + slower cluster GPUs), D = 1 / JC arms 1.  Extra links cost one queue slot each and exit at once.
# Uses ~/comp_bridge_agent/bin/submit.sh (copies the filled script to $D/jobs/, qsub -o $D/jobs/logs/).  NOT run by the wf4 build.
set -euo pipefail
(( $# == 4 )) || { sed -n 2,7p "$0"; exit 2; }
JOB=$1 LINKS=$2 SHA=$3 TAG=$4
[[ $JOB =~ ^[A-Za-z0-9]+:[0-9]+$ ]] || { echo "bad arm:seed $JOB"; exit 2; }
D=/SAN/intelsys/discoviz/tlimback_qclip; HERE=$(dirname "$(readlink -f "$0")"); SUB=$HOME/comp_bridge_agent/bin/submit.sh
GEN=${GEN_DIR:-/home/tilen/.claude/jobs/efb6a38f/tmp/wf4/gen}; mkdir -p "$GEN"
ssh -o BatchMode=yes beaker "test -f $D/code/$SHA/pepo.py && test -f $D/comb/cells8.pt && test -f $D/comb/edges8.pt" || { echo "code $D/code/$SHA/pepo.py or data missing"; exit 1; }
name=pA_${JOB/:/_s}; f=$GEN/${name}_$(date +%Y%m%d_%H%M%S).sh
sed -e "s|__NAME__|$name|g" -e "s|__JOB__|$JOB|g" -e "s|__CODE__|$D/code/$SHA|g" -e "s|__OUT__|$D/pepo_wf3/stageA/$TAG|g" -e "s|__SHA__|$SHA|g" \
    "$HERE/job_stageA_chain.tmpl.sh" > "$f"
bash -n "$f"; ! grep -q '__[A-Z]*__' "$f" || { echo "unfilled placeholder in $f"; exit 1; }
prev=""
for i in $(seq 1 "$LINKS"); do
    out=$(bash "$SUB" "$f" ${prev:+-hold_jid $prev}); echo "$out"
    prev=$(grep -oE 'Your job [0-9]+' <<<"$out" | grep -oE '[0-9]+') || { echo "no job id in submit output"; exit 1; }
    echo "link $i/$LINKS: job $prev"
done
echo "chain for $JOB: last job $prev (watch: bin/status.sh; logs $D/jobs/logs/$name.o<id>)"
