# SASRec (kang205/SASRec @ e373896): changes for G-repro and the benchmark

1. **Python 2 to 3 syntax** via the standard `lib2to3` converter (`git diff` shows every change): `print` statements, `xrange`, and dict iteration. Model and training logic are unchanged.
    - Reason: the only TensorFlow 1 build with A40 (sm_86) kernels is NVIDIA's nvidia-tensorflow 1.15.5, which requires Python 3.
2. **Environment:** bm-tf1 (Python 3.8, nvidia-tensorflow 1.15.5, numpy 1.21.6).
3. **Integer division preserved.** Python 2 `/` on integers floored the result; Python 3 needs `//` for the same behaviour:
    - `main.py:39`: `num_batch = len(user_train) // args.batch_size`. Without it, `range()` would get a float.
    - `modules.py:16`: the positional-encoding exponent `2*i//dim`.

    All other divisions are on floats or tensors, so their behaviour is unchanged.
4. **Evaluation hook, benchmark only** (`model.py`, 2 lines after `test_logits`): exposes `bench_last_seq` (the last-position sequence vector, `self.seq[:, -1, :]`) and `bench_item_table`. The released code scores 1 positive against 100 sampled negatives. The benchmark ranks all eligible candidates with the same dot-product scorer. Training is unchanged.
5. **Benchmark adapter** `sasrec_bench.py`:
   - Uses the released `Model`, `WarpSampler`, BCE loss and default hyperparameters.
   - Each train cascade is a user and each participant is an item.
   - Selection: validation NDCG@10 under full ranking, on 5,000 sampled validation queries. Evaluation runs every 20 epochs as released, plus every hour and at the end of training.
   - Ranks are computed in the graph. The run aborts unless the candidate count equals the floors' `n_candidates` on every query. In the smoke test this held on all 77,249 S queries.
- **`SCORE_ONLY=1` (2026-11-08, leakage test).** Skips training and scores the checkpoint already in OUT. Used by the leakage test (`opb leakage`) to score one checkpoint on the original and the cut world. Released results are unaffected.
6. **Resumable training for low-priority runs (2026-12-01).** Active only when `OPB_CKPT` is set (`benchmark_build/preempt.py`). Unset, the adapter runs exactly as in v1.0.
   - **What it saves:** all TF global variables (weights, Adam moments, beta powers) under one of two alternating prefixes, then a state file naming that prefix with the epoch, the next step, the best validation NDCG@10, the selection history and the trained hours. The best-model checkpoint in OUT is written as before.
   - **When:** at a batch boundary when SIGTERM or SIGUSR1 arrives (then exit 75), and every `OPB_CKPT_EVERY` seconds. A state with `trained=True` is written when training ends, so a later restart only scores.
   - **On resume:** the variables are restored and training continues at the saved epoch and step, with the same budget accounting and the same evaluation schedule.
   - **Not bit-identical.** The released `WarpSampler` draws batches in 3 worker processes that race on one queue, so v1.0 runs are not replayable either. On resume the workers get fresh seeds (`np.random.seed([SEED, epoch, step])`). The resumed run is statistically equivalent to an uninterrupted one.
   - **Test (Bluesky S, budget 0.05 h):** stopped at epoch 2 step 1,174, resumed, trained to the budget, selected and scored all 77,249 queries. The state holds the 64 Adam moment tensors.
