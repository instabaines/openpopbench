# TNCN (GraphPKU/TNCN @ 4c93a2a): G-repro notes

1. **The README example command runs one epoch only.** The vendored TGB argument parser defaults to `patience=0`. That run gave test MRR 0.347, against 0.718 on the leaderboard, and is not a valid reproduction attempt.
2. **Rerun with the paper's own tgbl-wiki hyperparameters** (arXiv 2406.07926, Table 5): `--num_neighbors 15 --num_epoch 20 --patience 5 --mem_dim 184 --emb_dim 184 --time_dim 100`. This is no tuning: the values are the authors'.
3. **Data:** the TGB v2 archive from TGB's current host, symlinked into the vendored `tgb/datasets/tgbl_wiki`.
4. **Benchmark adapter** `tncn_bench.py`:
   - **Released pieces:** the TNCN modules and `train()`, copied verbatim, because the example script runs at import.
   - **Hyperparameters:** the paper's Table 5 row for the TGB dataset nearest in edge count. Bluesky S maps to Review, Telegram to Coin.
   - **Messages:** a zero 1-dim message, since there are no edge features.
   - **Validation:** the released one-vs-many MRR with 20 uniform negatives, on 5,000 evenly spaced validation edges. Every validation edge still updates memory and neighbours.
   - **Edge ids:** the run asserts that train edges form a prefix of the stream, so the neighbour loader's insertion ids equal global edge ids.
   - **Scoring:** the released `test()` path, for every candidate, on the 10% query subsample (paper, Section 3.4).

- **Resumable training for low-priority runs (2026-12-01).** Active only when `OPB_CKPT` is set (`benchmark_build/preempt.py`). Unset, nothing changes.
  - **What it saves:** every epoch starts from a fresh memory and an empty neighbour graph, so an epoch end is a complete save point. A save holds the memory, GNN and predictor weights, the Adam state, the early-stopping state, the history, the trained hours and the RNG states. A stop request during an epoch or during scoring exits with code 75. A state with `trained=True` is written after training, so a later restart only scores.
  - **Optimizer state by parameter name:** the released code builds the optimizer from a Python `set` of parameters, whose order changes between processes. A saved Adam state therefore lined up with the wrong parameters after a restart (size mismatch). It is now saved and restored by parameter name. Adam's arithmetic does not depend on the order, so v1.0 results are unaffected.
  - **Trained-state restart:** the released memory module builds its message store in `__init__` on the CPU, and only a training epoch rebuilds it on the GPU. A restart that skips training now calls `reset_state()` first.
  - **Tests (Reddit S, sub10 queries):** with a 0.06 h budget, one run was stopped during scoring and restarted in the trained state. With a 0.2 h budget, a run was stopped after epoch 2, resumed at epoch 3 and trained to epoch 9. All stops and resumes worked.
  - **TNCN is not run-to-run deterministic on the GPU.** Two runs that were never stopped differ in their first-epoch loss (1.1091 and 1.1118). The tests therefore check the mechanics, not bit equality.
