"""Training-side leakage test, step A (paper, Section 6.1): fingerprint what a training loop reads.

An adapter calls `check(name=obj, ...)` at the point where its training loop would start. If LEAK_INPUTS is unset, the
call does nothing. If it is set to a path, the call writes {name: sha256} for every object to that path and exits, so no
training runs. Objects are canonicalized before hashing:
  numpy array / torch tensor  dtype, shape and C-order bytes (tensors moved to CPU)
  pandas DataFrame / Series   column names, dtypes and values in row order
  scipy sparse matrix         shape and the sorted COO triples
  dict / set                  sorted by key or value (keys and values hashed recursively)
  list / tuple                elements in order
  str / bytes / int / float / bool / None   their exact value (floats by their IEEE bytes)
  ("file", path)              the bytes of the file
  ("dir", path)               every file under the folder, by relative path
"""
import hashlib, json, os, struct, sys

import numpy as np


class Acc:
    """Streaming fingerprint for inputs too large to hold at once (e.g. per-query feature matrices on the GPU).
    add() takes anything _h accepts; add_gpu() takes a CUDA tensor and folds an exact universal hash of its raw bits
    (random 20-bit weights, fixed seed; split into 16-bit halves so int64 sums cannot overflow), so any changed bit
    changes the digest except with probability about 2^-60."""
    _W = {}

    def __init__(self): self.m = hashlib.sha256(); self.n = 0

    def add(self, x): _h(x, self.m); self.n += 1

    def add_gpu(self, x):
        import torch
        x = x.detach().contiguous()
        if x.dtype == torch.bool: x = x.to(torch.int32)
        if x.dtype in (torch.float64, torch.int64): b = x.view(torch.int32).reshape(-1).to(torch.int64)
        else: b = x.to(torch.float32 if x.is_floating_point() else torch.int32).view(torch.int32).reshape(-1).to(torch.int64)
        n = b.numel(); key = (n, str(b.device))
        if key not in Acc._W:
            g = torch.Generator(device="cpu"); g.manual_seed(20261125)
            Acc._W[key] = torch.randint(1, 1 << 20, (2, n), generator=g, dtype=torch.int64).to(b.device)
        W = Acc._W[key]; lo, hi = b & 0xFFFF, (b >> 16) & 0xFFFF
        s = torch.stack([(lo * W[0]).sum(), (hi * W[0]).sum(), (lo * W[1]).sum(), (hi * W[1]).sum()]).cpu().numpy()
        self.m.update(b"G" + str(tuple(x.shape)).encode() + str(x.dtype).encode()); self.m.update(s.tobytes()); self.n += 1

    def hexdigest(self): return f"{self.m.hexdigest()}:{self.n}"


def _h(x, m):
    t = type(x).__module__ + "." + type(x).__name__
    if isinstance(x, Acc): m.update(b"ACC" + x.hexdigest().encode())
    elif x is None: m.update(b"N")
    elif isinstance(x, bool): m.update(b"B1" if x else b"B0")
    elif isinstance(x, (int, np.integer)): m.update(b"I" + str(int(x)).encode())
    elif isinstance(x, (float, np.floating)): m.update(b"F" + struct.pack("<d", float(x)))
    elif isinstance(x, str): m.update(b"S" + str(len(x)).encode() + b":" + x.encode())
    elif isinstance(x, (bytes, bytearray)): m.update(b"Y" + str(len(x)).encode() + b":" + bytes(x))
    elif isinstance(x, tuple) and len(x) == 2 and x[0] in ("file", "dir") and isinstance(x[1], str):
        if x[0] == "file":
            m.update(b"file"); m.update(open(x[1], "rb").read())
        else:
            for root, _, fs in sorted(os.walk(x[1])):
                for f in sorted(fs):
                    p = os.path.join(root, f); m.update(b"path" + os.path.relpath(p, x[1]).encode()); m.update(open(p, "rb").read())
    elif isinstance(x, np.ndarray):
        if x.dtype == object:
            m.update(b"AO" + str(x.shape).encode()); [_h(v, m) for v in x.ravel().tolist()]
        else:
            m.update(b"A" + x.dtype.str.encode() + str(x.shape).encode()); m.update(np.ascontiguousarray(x).tobytes())
    elif t.startswith("torch.") and hasattr(x, "detach") and getattr(x, "is_sparse", False):
        c = x.detach().cpu().coalesce(); m.update(b"TS" + str(tuple(c.shape)).encode()); _h(c.indices(), m); _h(c.values(), m)
    elif t.startswith("torch.") and hasattr(x, "detach"): _h(x.detach().cpu().contiguous().numpy(), m)
    elif t == "torch.Size": _h(list(x), m)
    elif t.startswith("torch.") and type(x).__name__ == "device": _h(str(x), m)
    elif t.startswith("pandas.") and hasattr(x, "columns"):
        m.update(b"DF" + str(len(x)).encode())
        for c in x.columns: _h(str(c), m); _h(str(x[c].dtype), m); _h(x[c].to_numpy(), m)
    elif t.startswith("pandas.") and hasattr(x, "to_numpy"): m.update(b"SR"); _h(str(x.dtype), m); _h(x.to_numpy(), m)
    elif t.startswith("scipy.sparse"):
        c = x.tocoo(); o = np.lexsort((c.col, c.row))
        m.update(b"SP" + str(c.shape).encode()); _h(c.row[o], m); _h(c.col[o], m); _h(c.data[o], m)
    elif isinstance(x, dict):
        m.update(b"D" + str(len(x)).encode())
        items = [(_d(k), k, v) for k, v in x.items()]
        for kd, _, v in sorted(items, key=lambda z: z[0]): m.update(kd.encode()); _h(v, m)
    elif isinstance(x, (set, frozenset)):
        m.update(b"T" + str(len(x)).encode()); [m.update(d.encode()) for d in sorted(_d(v) for v in x)]
    elif isinstance(x, (list, tuple, range)):
        m.update(b"L" + str(len(x)).encode()); [_h(v, m) for v in x]
    else:
        raise TypeError(f"leak_inputs: cannot fingerprint {t}; pass its arrays instead")


def _d(x):
    m = hashlib.sha256(); _h(x, m); return m.hexdigest()


def check(**objs):
    path = os.environ.get("LEAK_INPUTS")
    if not path: return
    out = {k: _d(v) for k, v in objs.items()}
    if os.environ.get("LEAK_DUMP"):   # decoded comparison of differing objects: save them (streams keep only their digest)
        import pickle
        def cpu(x):
            if isinstance(x, Acc): return x.hexdigest()
            if hasattr(x, "detach"): x = x.detach().cpu(); return x.coalesce() if getattr(x, "is_sparse", False) else x
            if isinstance(x, dict): return {k: cpu(v) for k, v in x.items()}
            if isinstance(x, (list, tuple)) and not (len(x) == 2 and x[0] in ("file", "dir")): return type(x)(cpu(v) for v in x)
            return x
        pickle.dump({k: cpu(v) for k, v in objs.items()}, open(os.environ["LEAK_DUMP"], "wb"), protocol=4)
    json.dump(dict(script=os.path.abspath(sys.argv[0]), argv=sys.argv[1:], inputs=out), open(path, "w"), indent=1)
    print(f"[leak_inputs] {len(out)} objects fingerprinted -> {path}; exiting before training", flush=True)
    sys.exit(0)
