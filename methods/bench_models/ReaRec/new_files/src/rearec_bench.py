"""ReaRec (PRL, ID-based SASRec backbone; TangJiakai/ReaRec @ 7f46432 with the two documented fixes) on benchmark tables.
Released BaseReader, PRL model and Dataset, BaseRunner (training, full-ranking validation on the released main_metric
NDCG@20, early stop 10, best-model saving); released defaults except the G-repro-selected PRL temperatures
(--temperature 2.0, --temp_scale 1.0: the validation-selected configuration of the approved retry).

    model-env/bin/python rearec_bench.py BENCH FLOORS.parquet OUTDIR SEED [BUDGET_HOURS=8]

Data (released remap-CSV format, OUTDIR/rearec_data_seed<s>/bench/): one row per prediction instance, as in the released
Amazon files: user_id = cascade index, item_id = target participant p, history_id = earlier participants (the reader keeps
the last 50). train = every non-origin event of the TRAIN cascades; valid = every non-origin event of 2,000 validation
cascades (released selection); test = the same rows (read by the release, never used for selection).
Changes (BENCH_CHANGES.md): (1) the time budget: once spent, the next fit() returns NaN, which the released loop treats
as a stop ("Loss is Nan. Stop training") before reloading the best saved model.
Scoring: the released forward (stage 'infer') on the last <= 50 earlier events of each floors query; prediction logits
over the item table; candidates as floors_eval.py; ties count half; candidate counts must equal the floors' n_candidates.
"""
import argparse
import json
import os
import sys
import time

import duckdb
import numpy as np
import pandas as pd
import torch

B, FL, OUT, SEED = sys.argv[1:5]
SEED = int(SEED); BUDGET = float(sys.argv[5]) if len(sys.argv) > 5 else 8.0
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
DP = os.path.abspath(f"{OUT}/rearec_data_seed{SEED}"); D = f"{DP}/bench"; os.makedirs(D, exist_ok=True)
log = lambda s: print(f"[rearec {time.strftime('%H:%M:%S')}] {s}", flush=True)

con = duckdb.connect(); con.execute("SET threads=32; SET memory_limit='100GB'")
P = f"read_parquet('{B}/participants.parquet')"; cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {P}").fetchall()]
ev = con.execute(f"""SELECT e.cascade_id, e.participant_id, e.t, e."position", (CASE c.split WHEN 'train' THEN 0 WHEN 'val' THEN 1 ELSE 2 END)::TINYINT split
                     FROM read_parquet('{B}/events.parquet') e JOIN read_parquet('{B}/cascades.parquet') c USING (cascade_id)
                     ORDER BY e.cascade_id, e."position" """).fetchnumpy()
pa_ = con.execute(f"SELECT coalesce(first_seen_t, 9e18)::BIGINT f{', is_crawled' if 'is_crawled' in cols else ''} FROM {P} ORDER BY participant_id").fetchnumpy()
N = len(pa_["f"])
cstart = np.searchsorted(ev["cascade_id"], np.arange(ev["cascade_id"].max() + 2)); csplit = ev["split"][cstart[:-1]]
pid = ev["participant_id"].astype(np.int64)
rng = np.random.default_rng(SEED)
tr = [c for c in np.flatnonzero(csplit == 0) if cstart[c + 1] - cstart[c] >= 2]
va = rng.choice([c for c in np.flatnonzero(csplit == 1) if cstart[c + 1] - cstart[c] >= 2], 2000, replace=False)


def rows(cs, f):
    f.write("user_id,item_id,history_id\n")
    for c in cs:
        x = pid[cstart[c]:cstart[c + 1]]
        for j in range(1, len(x)): f.write(f"{c},{x[j]},{' '.join(map(str, x[max(0, j - 50):j]))}\n")


for name, cs in (("train", tr), ("valid", va), ("test", va)):
    with open(f"{D}/bench.{name}.remap.csv", "w") as f: rows(cs, f)
# the reader sizes the item table from the largest id seen; make the last participant appear (as a history item of one extra row)
with open(f"{D}/bench.train.remap.csv", "a") as f: f.write(f"{tr[0]},{pid[cstart[tr[0]] + 1]},{N - 1}\n")
log(f"{N:,} items, {len(tr):,} train cascades, 2,000 validation cascades exported")

from helpers.BaseReader import BaseReader  # noqa: E402
from helpers.BaseRunner import BaseRunner  # noqa: E402
from models.PRL import PRL  # noqa: E402
from utils import utils  # noqa: E402
from utils.constants import ITEM_SEQ, ITEM_SEQ_LEN, ITEM_ID, MAX_ITEM_SEQ_LEN  # noqa: E402
import main as M  # noqa: E402

# ---- change (5), 2026-12-03: progressive-learning loss one reasoning step at a time (memory only). Active only with
# CHUNKED_PL=1; unset, the released PRL.loss runs. The released loss builds the logits of every reasoning step over every
# item at once ([B, T, N], plus a scaled copy and the softmax kept for backward); on Bluesky M at p_f 0.35 one batch of
# epoch 2 needed 7.6 GiB more than the 44 GiB A40 had. Here each step's cross-entropy is summed under gradient
# checkpointing (its logits are recomputed in backward), then divided by the count of non-ignored rows, which is what the
# released mean over the B*T rows is. Same loss and gradients up to float summation order. Everything else is copied
# from the released PRL.loss unchanged.
if os.environ.get("CHUNKED_PL") == "1":
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    def _pl_step(th, emb, lab, scale, ign):
        return F.cross_entropy(torch.matmul(th, emb.transpose(0, 1)) / scale, lab, ignore_index=ign, reduction="sum")

    def _loss_chunked(self, out_dict):
        batch_size = len(out_dict[ITEM_ID])
        logits = out_dict["prediction"]
        labels = out_dict[ITEM_ID]
        repeat_times = out_dict["model_output"].shape[0] // len(labels)
        loss = self.loss_fct(logits, labels)
        test_item_embs = out_dict["test_item_embs"]  # (N, D)
        # progressive learning loss, one step at a time
        thinking_embs = out_dict["model_output"][:, :-1, :]  # (B, T, D)
        T = thinking_embs.shape[1]
        temp_scales = self.temperature * (self.temp_scale ** torch.arange(T, 0, -1).to(logits.device))
        th = thinking_embs[:batch_size]
        pl_sum = sum(checkpoint(_pl_step, th[:, t], test_item_embs, labels, temp_scales[t], self.loss_fct.ignore_index, use_reentrant=False)
                     for t in range(T))
        pl_loss = pl_sum / ((labels != self.loss_fct.ignore_index).sum() * T)
        # thinking contrastive loss (released, with the BENCH fix for the undefined cl_loss)
        cl_loss = 0.0
        if repeat_times > 1 and self.cl_weight > 0:
            view1_embs = out_dict["model_output"][:batch_size, 1:, :]
            view2_embs = out_dict["model_output"][batch_size:, 1:, :]
            T = view1_embs.shape[1]
            similarity_matrix = torch.einsum("btd,ktd->btk", view2_embs, view1_embs) / self.temperature
            labels = torch.arange(similarity_matrix.shape[0]).to(view1_embs.device)
            cl_loss = self.loss_fct(similarity_matrix.permute(0, 2, 1), labels.unsqueeze(1).expand(-1, T))
        return loss + self.pl_weight * pl_loss + self.cl_weight * cl_loss

    PRL.loss = _loss_chunked

parser = PRL.parse_model_args(BaseRunner.parse_runner_args(BaseReader.parse_data_args(M.parse_global_args(argparse.ArgumentParser()))))
args, _ = parser.parse_known_args(["--dataset", "bench", "--path", DP, "--random_seed", str(SEED), "--temperature", os.environ.get("TAU", "2.0"), "--temp_scale", os.environ.get("ALPHA", "1.0"),   # TAU/ALPHA: tuning check (2026-11-13); defaults = benchmark config
                                  
                                   "--gpu", os.environ.get("CUDA_VISIBLE_DEVICES", "0")])
if os.environ.get("MAX_EPOCHS"): args.epoch = int(os.environ["MAX_EPOCHS"])   # one full epoch at scale (paper, Section 4.4)
if os.environ.get("BATCH"): args.batch_size = int(os.environ["BATCH"])
if os.environ.get("EVAL_BATCH"): args.eval_batch_size = int(os.environ["EVAL_BATCH"])  # validation batch: memory only, metrics unchanged          # largest batch that fits (probe), when the released one does not
args.device = torch.device("cuda"); args.log_file = f"{OUT}/rearec_log_seed{SEED}/run.log"; args.model_path = f"{OUT}/rearec_ckpt_seed{SEED}/PRL.pt"
args.model_name = "PRL"
for p in (args.log_file, args.model_path): os.makedirs(os.path.dirname(p), exist_ok=True)
import logging as _lg   # 2026-10-30: the released runner logs each validation via logging; attach the log file so the history is kept
_lg.basicConfig(filename=args.log_file, level=_lg.INFO, format="%(asctime)s %(message)s", force=True)
utils.init_seed(args.random_seed)
_evl = utils.eval_list_columns
def _int_lists(df):
    """The released reader parses history lists as floats; the item count then becomes a float whenever the largest id occurs
    only in a history (seen from M upward). Same values, integer dtype (the reader casts the lists to long tensors anyway)."""
    df = _evl(df)
    for c in df.columns:
        if df[c].dtype == object and len(df) and isinstance(df[c].iloc[0], np.ndarray): df[c] = df[c].apply(lambda x: x.astype(np.int64))
    return df
utils.eval_list_columns = _int_lists
import helpers.BaseReader as _BR; _BR.utils.eval_list_columns = _int_lists
corpus = BaseReader(args)
assert corpus.n_items - 1 >= N, f"item table {corpus.n_items} smaller than the population {N}"
model = PRL(args, corpus).to(args.device)
data = {ph: PRL.Dataset(model, corpus, ph) for ph in ("train", "valid", "test")}
for ph in data: data[ph].prepare()
if os.environ.get("LEAK_INPUTS"):   # training-side leakage test, step A (paper, Section 6.1)
    sys.path.insert(0, os.path.join(os.environ.get("OPB_ROOT", "."), "benchmark_build", "leakage")); import leak_inputs
    leak_inputs.check(export_dir=("dir", D), n_items=int(corpus.n_items), n_users=int(getattr(corpus, "n_users", -1)),
                      args={k: str(v) for k, v in vars(args).items() if k not in ("gpu", "device", "path", "log_file", "model_path")},
                      init_model=dict(model.state_dict()))
runner = BaseRunner(args)


def _chunked_evaluate(dataset, topks, metrics):
    """Change (2), 2026-10-25: the released predict() stacks the full [validation rows x items] score matrix on the GPU
    (26 GiB on Bluesky M). Same predictions, same evaluate_method, applied per eval batch; every metric is a mean over
    rows, so the row-weighted average of the per-batch results equals the released value exactly."""
    from torch.utils.data import DataLoader as _DL
    import helpers.BaseRunner as _BRm
    dataset.model.eval(); tot, n = {}, 0
    for batch in _DL(dataset, batch_size=runner.eval_batch_size, shuffle=False, num_workers=runner.num_workers, collate_fn=dataset.collate_batch):
        with torch.no_grad():
            pred = dataset.model(utils.batch_to_gpu(batch, dataset.model.device), stage="infer")["prediction"].detach()
        pred[:, -1] = -torch.inf
        _, top = torch.topk(pred, k=max(topks), dim=1)                     # as evaluate_method, per batch, unrounded sums
        pos = top.cpu().numpy() == batch[ITEM_ID].cpu().numpy().reshape(-1, 1)        # batch_to_gpu moves the batch in place
        for mt in metrics:
            for k, r in zip(topks, getattr(_BRm, mt)(pos, topks)): tot[f"{mt}@{k}"] = tot.get(f"{mt}@{k}", 0.0) + float(r.sum())
        n += pos.shape[0]
    return {k: round(v / n, 4) for k, v in tot.items()}            # released rounding, applied once


if os.environ.get("CHUNKED_EVAL"): runner.evaluate = _chunked_evaluate
if os.environ.get("PROBE"):   # feasibility probe: the released training step (BaseRunner.fit body) at decreasing batch sizes
    sys.path.insert(0, os.path.join(os.environ.get("OPB_ROOT", "."), "benchmark_build")); from probe_util import probe
    from torch.utils.data import DataLoader
    model.optimizer = runner._build_optimizer(model); data["train"].actions_before_epoch(); model.train(); _it = {}
    def _step(bs):
        if bs not in _it: _it[bs] = iter(DataLoader(data["train"], batch_size=bs, shuffle=True, num_workers=4, collate_fn=data["train"].collate_batch))
        try: batch = next(_it[bs])
        except StopIteration: _it.pop(bs); return _step(bs)
        batch = utils.batch_to_gpu(batch, model.device); model.optimizer.zero_grad()
        loss = model.loss(model(batch, epoch=1)); loss.backward(); model.optimizer.step()
    probe(_step, len(data["train"]), int(args.batch_size), os.environ["PROBE"], method="ReaRec", bench=B, users=N)
t0 = time.time(); _fit = runner.fit


def fit(dataset, epoch=-1):
    """Change (1): once the budget is spent, return NaN so the released loop stops and reloads the best model."""
    if (time.time() - t0) / 3600 > BUDGET: return float("nan")
    return _fit(dataset, epoch=epoch)


runner.fit = fit
# ---- change (4), 2026-12-01: resumable training for low-priority (preemptible) runs. Active only with OPB_CKPT set
# (benchmark_build/preempt.py); unset, runner.train below is the released loop. train_r is the released BaseRunner.train
# (default test_epoch / check_epoch, which do nothing) and fit_r the released BaseRunner.fit, with saves at batch
# boundaries and at epoch ends. On resume the epoch's shuffle order is replayed from the saved RNG state and the done
# batches are skipped; then the RNG state at the stop point is restored, so the run continues as if never stopped.
sys.path.insert(0, os.path.join(os.environ.get("OPB_ROOT", "."), "benchmark_build")); import preempt  # noqa: E402
RES = preempt.load()
if preempt.on:
    import gc
    import logging
    from torch.utils.data import DataLoader
    assert runner.test_epoch <= 0 and runner.check_epoch == 0, "train_r covers the default test_epoch / check_epoch only"
    _cur = dict(epoch=0, main=[], valid=[])

    def _save(**kw):
        preempt.save(dict(_cur, **kw, model=model.state_dict(), opt=model.optimizer.state_dict(), elapsed=time.time() - t0,
                          rng_now=preempt.rng_state()))

    def fit_r(dataset, epoch, here):
        global t0
        if (time.time() - t0) / 3600 > BUDGET: return float("nan")              # change (1)
        if model.optimizer is None: model.optimizer = runner._build_optimizer(model)
        k, loss_lst = 0, []
        if here is not None and here["batch"] > 0:
            ts = time.time(); rng_epoch = here["rng_epoch"]; preempt.set_rng(rng_epoch)
        else:
            rng_epoch = preempt.rng_state()
        dataset.actions_before_epoch(); model.train()
        dl = DataLoader(dataset, batch_size=runner.batch_size, shuffle=True, num_workers=runner.num_workers,
                        collate_fn=dataset.collate_batch, pin_memory=runner.pin_memory)
        it = iter(dl)
        if here is not None and here["batch"] > 0:
            for _ in range(here["batch"]): next(it)
            k, loss_lst = here["batch"], list(here["loss_lst"]); preempt.set_rng(here["rng_now"]); t0 += time.time() - ts   # the skip is not training time
            log(f"resumed epoch {epoch} at batch {k:,} of {len(dl):,} (skip {time.time() - ts:.0f} s)")
        for batch in it:
            if preempt.due():
                _save(batch=k, loss_lst=list(loss_lst), rng_epoch=rng_epoch)
                if preempt.stop_requested(): preempt.exit_preempted(f"epoch {epoch}, batch {k:,}")
            batch = utils.batch_to_gpu(batch, model.device)
            model.optimizer.zero_grad()
            out_dict = model(batch, epoch=epoch)
            loss = model.loss(out_dict)
            loss.backward()
            if runner.clip_grad: torch.nn.utils.clip_grad_norm_(model.parameters(), runner.max_norm)
            model.optimizer.step()
            loss_lst.append(loss.detach().cpu().data.numpy()); k += 1
            if os.environ.get("OPB_CKPT_TRACE"): open(os.environ["OPB_CKPT_TRACE"], "a").write(f"{epoch}\t{k}\t{loss_lst[-1]!r}\n")
        return np.mean(loss_lst).item()

    def train_r(data_dict):
        global t0
        st, e0 = RES, 0
        if st is not None:
            model.optimizer = runner._build_optimizer(model)
            model.load_state_dict(st["model"]); model.optimizer.load_state_dict(st["opt"])
            _cur.update(main=list(st["main"]), valid=list(st["valid"])); e0 = st["epoch"]; t0 = time.time() - st["elapsed"]
            preempt.set_rng(st["rng_now"])
            log(f"resumed at epoch {e0 + 1}, batch {st['batch']:,}, {st['elapsed'] / 3600:.2f} h trained")
        main, valid = _cur["main"], _cur["valid"]
        runner._check_time(start=True)
        for epoch in range(e0, runner.epoch):
            _cur["epoch"] = epoch
            here = st if (st is not None and epoch == e0) else None
            runner._check_time(); gc.collect(); torch.cuda.empty_cache()
            loss = fit_r(data_dict["train"], epoch + 1, here)
            if np.isnan(loss):
                logging.info("Loss is Nan. Stop training at %d." % (epoch + 1)); break
            training_time = runner._check_time()
            valid_result = runner.evaluate(data_dict["valid"], [runner.main_topk], runner.metrics)
            valid.append(valid_result); main.append(valid_result[runner.main_metric])
            logging_str = "Epoch {:<5} loss={:<.4f} [{:<3.1f} s]	valid=({})".format(epoch + 1, loss, training_time, utils.format_metric(valid_result))
            testing_time = runner._check_time()
            logging_str += " [{:<.1f} s]".format(testing_time)
            if max(main) == main[-1] or (hasattr(model, "stage") and model.stage == 1):
                model.save_model(); logging_str += " *"
            logging.info(logging_str)
            if runner.early_stop > 0 and runner.eval_termination(main):
                logging.info("Early stop at %d based on valid result." % (epoch + 1)); break
            if preempt.due():                                                     # epoch end: resume at the next epoch
                _cur["epoch"] = epoch + 1; _save(batch=0, loss_lst=[], rng_epoch=None)
                if preempt.stop_requested(): preempt.exit_preempted(f"after epoch {epoch + 1}")
        best_epoch = main.index(max(main))
        logging.info(os.linesep + "Best Iter(valid)={:>5}\t valid=({}) [{:<.1f} s] ".format(best_epoch + 1, utils.format_metric(valid[best_epoch]), runner.time[1] - runner.time[0]))
        model.load_model()

    runner.train = train_r
if RES is not None and RES.get("trained"):          # change (4): training finished before a preemption; score its best model
    train_hours = RES["train_hours"]
elif os.environ.get("SCORE_ONLY"):   # change (3), 2026-10-29: score the saved best checkpoint (training ended; our scoring step had failed)
    train_hours = float(os.environ.get("TRAIN_HOURS", "nan"))
else:
    runner.train(data)                                   # released: trains, validates (NDCG@20), saves best, reloads it
    train_hours = (time.time() - t0) / 3600
    if preempt.on: preempt.save(dict(trained=True, train_hours=train_hours))           # change (4)
model.load_model(); model.eval()

fl = pd.read_parquet(FL).sort_values("event_row").reset_index(drop=True)
erow = con.execute(f"""SELECT cascade_id, "position" FROM read_parquet('{B}/events.parquet') ORDER BY t, cascade_id, "position" """).fetchnumpy()
qc, qp = erow["cascade_id"][fl.event_row.values], erow["position"][fl.event_row.values]
first = torch.from_numpy(pa_["f"]).cuda(); elig = torch.from_numpy(pa_["is_crawled"].astype(bool) if "is_crawled" in pa_ else np.ones(N, bool)).cuda()
PAD = corpus.n_items - 1; Rk = np.zeros(len(fl)); nc = np.zeros(len(fl)); QB = int(os.environ.get("QB", 256)); t1 = time.time()   # QB: scoring batch (memory only)
with torch.no_grad():
    for b0 in range(0, len(fl), QB):
        idx = list(range(b0, min(b0 + QB, len(fl)))); S = np.full((len(idx), MAX_ITEM_SEQ_LEN), PAD, np.int64); lens = []
        for r, i in enumerate(idx):
            s0 = cstart[qc[i]]; w = pid[s0:s0 + qp[i]][-MAX_ITEM_SEQ_LEN:]; S[r, MAX_ITEM_SEQ_LEN - len(w):] = w; lens.append(len(w))   # left padding, as the reader
        fd = {ITEM_SEQ: torch.from_numpy(S).cuda(), ITEM_SEQ_LEN: torch.tensor(lens).cuda(), ITEM_ID: torch.zeros(len(idx), dtype=torch.long).cuda()}
        lg = model(fd, stage="infer")["prediction"][:, :N]
        for r, i in enumerate(idx):
            s0 = cstart[qc[i]]; j = s0 + qp[i]; y = int(pid[j]); tq = int(ev["t"][j])
            cand = elig & (first < tq); cand[torch.from_numpy(pid[s0:j]).cuda()] = False; cand[y] = True
            v = lg[r, y]; c = lg[r][cand]; Rk[i] = 1 + float((c > v).sum()) + 0.5 * (float((c == v).sum()) - 1); nc[i] = float(cand.sum())
assert np.array_equal(nc, fl.n_candidates.values), "candidate set differs from floors"
log(f"scored {len(fl):,} queries in {time.time() - t1:.0f} s")
out = fl[["event_row", "cascade_id", "participant_id", "t", "split", "position", "in_all_sample", "in_novel_sample", "novel", "n_candidates"]].copy()
out["rank_rearec"] = Rk; out.to_parquet(f"{OUT}/rearec_seed{SEED}.parquet", index=False)
json.dump(dict(seed=SEED, train_hours=train_hours, budget_h=BUDGET, args={k: str(v) for k, v in vars(args).items()}), open(f"{OUT}/rearec_seed{SEED}.json", "w"), indent=1)
log("DONE")
