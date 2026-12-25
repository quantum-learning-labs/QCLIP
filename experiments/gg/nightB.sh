#!/usr/bin/env bash
cd /cs/research/pplv/comp_bridge/qclip_wt/gg; sleep 60; bash experiments/gg/queueN.sh b; bash experiments/gg/queueN.sh w2; bash experiments/gg/evalN.sh coco hc hd; bash experiments/gg/evalN.sh text hc hd gd gw
for i in $(seq 120); do [ -f out/gg/runs/hw_e30d64_s0/results.json ] && [ -f out/gg/runs/hw_e30d64_s1/results.json ] && break; sleep 60; done; bash experiments/gg/evalN.sh text hw; echo NIGHTB END
