#!/bin/bash
#$ -S /bin/bash
#$ -N pepo4resume
#$ -l h_rt=00:59:00
#$ -l tmem=16G
#$ -l h_vmem=32G
#$ -l h=!strangepork*&!seymour4*&!animal-206-2*&!seymour1*
#$ -o /SAN/intelsys/discoviz/tlimback_qclip/jobs/logs/
#$ -j y
# wf4: CPU-only test of pepo.py resume (test_resume.py), the unchanged unit tests (test_pepo.py, regression), and signal delivery through singularity
# with the same forwarding wrapper as the Stage A chain template.  Writes only under $W/test_<JOB_ID>/.
set -uo pipefail
echo "[job] $JOB_NAME $JOB_ID on $(hostname -s) start=$(date -Is)"
D=/SAN/intelsys/discoviz/tlimback_qclip; RT=$D/runtime; W=$D/pepo_wf3/wf4; cd $W
X="singularity exec -B /SAN/intelsys/discoviz -B $RT/qclip_rt.sqfs:/opt/qclip_rt:image-src=/ --env PYTHONUNBUFFERED=1,PYTHONDONTWRITEBYTECODE=1,OMP_NUM_THREADS=4,DEV=cpu,COMB_SRC=$D/comb $RT/ubuntu2404.sqfs"; PY=/opt/qclip_rt/env/bin/python
md5sum pepo.py test_pepo.py test_resume.py
$X $PY -c "import torch; print('torch', torch.__version__, 'threads', torch.get_num_threads())"
T=$W/test_$JOB_ID
echo "[job] === resume test"; $X $PY test_resume.py $T; echo "[job] resume test exit $?"
echo "[job] === unit tests (regression, default GATHER=select)"; $X $PY test_pepo.py 2>&1 | grep -E "^(PASS|FAIL|SUMMARY)"; echo "[job] unit tests done"

# --- signals through singularity, via the forwarding wrapper of job_stageA_chain.tmpl.sh
fwd_run() {   # run "$@" in the background, forward TERM/USR1/USR2/XCPU/INT to it, return its exit code
    "$@" & local c=$!
    for s in TERM USR1 USR2 XCPU INT; do trap "echo \"[job] got SIG$s, forwarding to $c\"; kill -$s $c 2>/dev/null" $s; done
    while kill -0 $c 2>/dev/null; do wait $c; done; wait $c; local rc=$?
    trap - TERM USR1 USR2 XCPU INT; return $rc
}
S=$T/sig; mkdir -p $S
$X $PY - $S <<'PY'
import sys, random, torch; sys.path.insert(0, '.'); import pepo as P
S = sys.argv[1]; N, ntr, g = 60, 50, 3; G = torch.Generator().manual_seed(0)
tc = torch.cat([torch.randint(0, 50, (300, 2), generator=G), torch.randint(1, 40, (300, 4), generator=G)], 1)
fc = [random.Random(i).sample(range(300), 4) for i in range(N)]
torch.save(dict(V=torch.ones(N, 36, dtype=torch.bool), ntr=ntr, fc=fc, tc=tc, fv=fc, tv=tc, nn=50, nt=40), f'{S}/comb.pt'); torch.save(dict(X=torch.randn(N, 9, 256).half()), f'{S}/cells.pt')
PY
for SIG in USR1 TERM; do
    O=$S/out_$SIG
    ( export SINGULARITYENV_STEPS=100000 SINGULARITYENV_BS=8 SINGULARITYENV_CKPT_EVERY=100000; fwd_run $X $PY pepo.py run $S/comb.pt $S/cells.pt $O T2:0 > $S/log_$SIG.txt 2>&1 ) &
    sub=$!
    for i in $(seq 1 600); do [[ -f $O/T2_s0.steps.tsv ]] && (( $(wc -l < $O/T2_s0.steps.tsv) >= 20 )) && break; sleep 1; done
    echo "[job] sending SIG$SIG to the wrapper subshell $sub after $(wc -l < $O/T2_s0.steps.tsv) steps"; kill -$SIG $sub
    wait $sub; echo "[job] wrapper exit $?"; grep -E "got SIG|\[resume\]|RUN STOPPED|Traceback" $S/log_$SIG.txt
    $X $PY -c "import torch; c = torch.load('$O/T2_s0.ckpt.pt', weights_only=False); n = sum(1 for l in open('$O/T2_s0.steps.tsv') if not l.startswith('#')); print('SIGNAL $SIG', 'PASS' if c['step'] == n else 'FAIL', 'checkpoint step', c['step'], 'step lines', n)"
done
echo "[job] end=$(date -Is)"
