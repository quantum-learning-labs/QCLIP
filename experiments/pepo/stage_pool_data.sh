#!/usr/bin/env bash
# Copy the Stage A inputs that exist only on the cluster to tails for the pool (run on the MSI; streams beaker -> MSI -> tails, md5-checked).
# cells8.pt 3.54 GB (md5 8a44fe9c...), edges8.pt 51 MB (a1325eae...). comb.pt is already on tails (rd_wf3/comb.pt).  NOT run by the wf4 build.
# Writes new files only, in qclip_wt/scratch_wf3/wf4/inputs/ (tails comp_bridge, 27 GB free on 31 Dec); refuses to overwrite.
set -euo pipefail
CL=/SAN/intelsys/discoviz/tlimback_qclip/comb; DST=/cs/research/pplv/comp_bridge/qclip_wt/scratch_wf3/wf4/inputs
declare -A MD5=([cells8.pt]=8a44fe9cbe8160ed78b7e8b5948f52f5 [edges8.pt]=a1325eaeb37743032879cabc327639e4)
ssh tails-agent "mkdir -p $DST"
for f in edges8.pt cells8.pt; do
    ssh tails-agent "test ! -e $DST/$f" || { echo "$DST/$f exists; not overwriting"; continue; }
    ssh -o BatchMode=yes beaker "cat $CL/$f" | ssh tails-agent "cat > $DST/$f.part"
    got=$(ssh tails-agent "md5sum $DST/$f.part" | cut -d' ' -f1)
    [[ $got == "${MD5[$f]}" ]] || { echo "md5 mismatch for $f: $got (left as $DST/$f.part)"; exit 1; }
    ssh tails-agent "mv -n $DST/$f.part $DST/$f"; echo "$f ok ($got)"
done
# comb.pt on tails vs cluster (expected equal; a mismatch means the pool and cluster runs would see different data)
a=$(ssh tails-agent "md5sum /cs/research/pplv/comp_bridge/qclip_wt/enc/experiments/enc/sam/rd_wf3/comb.pt" | cut -d' ' -f1); b=$(ssh -o BatchMode=yes beaker "md5sum $CL/comb.pt" | cut -d' ' -f1)
echo "comb.pt tails $a cluster $b $([[ $a == $b ]] && echo EQUAL || echo DIFFERENT)"
