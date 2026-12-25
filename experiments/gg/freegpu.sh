#!/usr/bin/env bash
# prints the pool nodes whose GPU nobody uses right now (no compute process, < 1.2 GB, < 5 % busy)
for h in smew scaup shoveler goosander mandarin ruddy canada pintail cackling crested bufflehead harlequin shelduck aylesbury eider gressingham pochard scoter wigeon; do (
  o=$(ssh -n -o ConnectTimeout=6 -o BatchMode=yes $h-l.cs.ucl.ac.uk "nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits; nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l" 2>/dev/null | tr -d ' ' | tr '\n' ',')
  IFS=, read -r m u a _ <<< "$o"; [ -n "${VERBOSE:-}" ] && echo "$h mem=$m util=$u procs=$a" >&2
  [[ $m =~ ^[0-9]+$ && $u =~ ^[0-9]+$ && $a =~ ^[0-9]+$ ]] && (( m < 1200 && u < 5 && a == 0 )) && echo $h ) & done; wait; exit 0
