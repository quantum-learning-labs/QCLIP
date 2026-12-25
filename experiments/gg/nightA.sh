#!/usr/bin/env bash
cd /cs/research/pplv/comp_bridge/qclip_wt/gg; bash experiments/gg/queueN.sh a; bash experiments/gg/queueN.sh w1; bash experiments/gg/evalN.sh dir hc hd hw; bash experiments/gg/evalN.sh coco hw; echo NIGHTA END
