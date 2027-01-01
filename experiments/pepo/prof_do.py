"""wf8b profile wrapper: runs pepo.py unchanged (sys.argv passed through) and times every optimiser step (cuda-synchronised timestamp at each
clip_grad_norm_ call); prints median / mean s per step after the first 10 steps and the peak GPU memory at exit (STOP_AT ends the run)."""
import os, sys, time, atexit, runpy, torch
ts = []; _clip = torch.nn.utils.clip_grad_norm_
PK = {}
def _wrap(*a, **k):
    if torch.cuda.is_available(): torch.cuda.synchronize()
    if len(ts) == 0 and torch.cuda.is_available():                                              # before the first step's clip: setup + lambda calibration + step 1 fwd/bwd
        PK['setup_GB'] = torch.cuda.max_memory_allocated() / 2 ** 30
    if len(ts) == 1 and torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()           # steady state = steps 2..
    ts.append(time.time()); return _clip(*a, **k)
torch.nn.utils.clip_grad_norm_ = _wrap
def _report():
    d = [b - a for a, b in zip(ts, ts[1:])][10:]
    if d: print(f'PROF {os.environ.get("PROF_TAG", "")} steps {len(ts)} median s/step {sorted(d)[len(d) // 2]:.4f} mean {sum(d) / len(d):.4f} '
                f'min {min(d):.4f} max {max(d):.4f} peak_alloc_GB_until_step1 {PK.get("setup_GB", float("nan")):.2f} steady_peak_alloc_GB {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} steady_peak_reserved_GB {torch.cuda.max_memory_reserved() / 2 ** 30:.2f}', flush=True)
atexit.register(_report)
sys.argv = [os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pepo.py')] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
