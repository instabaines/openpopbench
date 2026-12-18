"""Opt-in checkpoint and resume for low-priority (preemptible) runs, added 2026-12-01 for the runs on the p_f = 0.35 M tiers.

Off unless OPB_CKPT is set. When it is off, every function here is a no-op and the adapters run exactly as in v1.0.

    OPB_CKPT=<file>        state file (a torch.save dict), written atomically (tmp file + rename)
    OPB_CKPT_EVERY=<s>     periodic save interval in seconds (default 1800)

SIGTERM or SIGUSR1 sets a stop flag. The adapter saves at its next safe point (a batch boundary) and exits with code 75
(PREEMPTED), which tells the scheduler to queue the job again. A SIGKILL loses at most OPB_CKPT_EVERY seconds of work.
"""
import os
import random
import signal
import sys
import time

import numpy as np

try:
    import torch
except ImportError:      # the TF1 environment (SASRec) has no torch: plain pickle, no torch RNG
    torch = None
import pickle

PATH = os.environ.get("OPB_CKPT")
EVERY = float(os.environ.get("OPB_CKPT_EVERY", "1800"))
PREEMPTED = 75
on = bool(PATH)
_stop = [False]
_last = [time.time()]

_PID = os.getpid()

if on:
    def _handler(signum, frame):
        if os.getpid() != _PID:      # a forked worker inherited this handler: behave as the default SIGTERM (exit)
            os._exit(128 + signum)
        _stop[0] = True
        print(f"[preempt] signal {signum}: saving at the next safe point", flush=True)
    signal.signal(signal.SIGTERM, _handler)
    signal.signal(signal.SIGUSR1, _handler)


def stop_requested():
    return _stop[0]


def due():
    """True when a save should happen now: a stop was requested or the periodic interval has passed."""
    return on and (_stop[0] or time.time() - _last[0] > EVERY)


def rng_state():
    if torch is None:
        return dict(py=random.getstate(), np=np.random.get_state(), torch=None, cuda=None)
    return dict(py=random.getstate(), np=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def set_rng(s):
    random.setstate(s["py"]); np.random.set_state(s["np"])
    if torch is None: return
    torch.set_rng_state(s["torch"])
    if s.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


def save(state):
    tmp = PATH + ".tmp"
    if torch is None:
        with open(tmp, "wb") as f: pickle.dump(state, f)
    else:
        torch.save(state, tmp)
    os.replace(tmp, PATH)
    _last[0] = time.time()
    print(f"[preempt] saved {PATH} ({time.strftime('%H:%M:%S')})", flush=True)


def load():
    if not on or not os.path.exists(PATH):
        return None
    if torch is None:
        with open(PATH, "rb") as f: s = pickle.load(f)
    else:
        s = torch.load(PATH, map_location="cpu", weights_only=False)
    print(f"[preempt] resuming from {PATH}", flush=True)
    return s


def exit_preempted(msg=""):
    print(f"[preempt] {msg} exit {PREEMPTED}", flush=True)
    sys.exit(PREEMPTED)
