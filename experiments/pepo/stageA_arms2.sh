# PEPO Stage A core job lists, v2 (wf5, 31 Dec 2026 17:40; addendum sec. 4 core = no T2F, no family P).
# Phases per queue, run in order; a phase starts only when every job of the previous phase is done. "cheap|<proc 1 jobs>|<proc 2 jobs>" = two processes
# on the GPU (taskset 0-7 / 8-15); "d2|<jobs>" = one process (taskset 0-15).  Seed 0 of every arm before seeds 1 and 2 (balanced partial results).
# v1 (stageA_arms.sh, used by the first launch at 17:30) ran all cheap seeds before qA's D = 2 phase; v2 moves T2 / T2N / T2PS seed 0 ahead of cheap seeds 1-2.
# Missing core arms (not implemented, see stageA_launch.md): T2N2 (needs panoptic piece masks), T2NR (its control).  T2N = the addendum's T2N1.
QA_PHASES=("cheap|T1g:0 T1:0 JCn:0|JCtn:0 JCCtn:0 JCCn:0"
           "d2|T2:0 T2N:0 T2PS:0"
           "cheap|T1g:1 T1:1 JCn:1 T1g:2 T1:2 JCn:2|JCtn:1 JCCtn:1 JCCn:1 JCtn:2 JCCtn:2 JCCn:2"
           "d2|T2:1 T2N:1 T2PS:1 T2:2 T2N:2 T2PS:2"
           "d2w8|T2D:0 T2D:1 T2D:2")
QB_PHASES=("d2|T2G:0 T2S:0 T2c:0 T2G:1 T2G:2"
           "d2w8|T2DO:0 T2DO:1 T2DO:2"
           "d2|T2S:1 T2c:1 T2S:2 T2c:2")
# wf8b (1 Jan 2027 ~04:30): appended T2D seeds 0-2 (qA, after its current phases) and T2DO seeds 0-2 (the plan's T2DS; qB), kind d2w8 = wf8 code
# (scratch_wf3/wf8/pepo.py, DO_PAIRS; see stageA_queue2.sh).  qB's single phase was split so that the HELD jobs T2S / T2c seeds 1-2 (NOTES 31 Dec ~22:30:
# hold until T2 s0's MI at steps 1500-3000 is read; user decision) come LAST, after T2DO; T2G seeds 1-2 (kept by the synthesis) stay ahead.  Same job set
# as before plus the six new jobs; no job removed.
