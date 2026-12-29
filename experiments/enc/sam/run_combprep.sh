E=/cs/research/pplv/comp_bridge/qclip_wt/enc; cd $E/experiments/enc/sam; export DEV=cpu PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 ENC_FEATS=/tmp/tlimback_enc/; PY=/cs/research/pplv/comp_bridge/.venv/bin/python; T=/tmp/tlimback_scale/
$PY fetch2.py &
mkdir -p -m 700 $T; for f in feat.pt weak_D2.pt; do scp -q -o BatchMode=yes pintail-l.cs.ucl.ac.uk:$T$f $T$f || echo COPY FAILED $f; done; ls -la $T; $PY comb_prep.py $T; wait
