# Benchmark changes to the official TPNet release (lxd99/TPNet @ 7dd0cf4)

The G-repro run used the unmodified README command (Wikipedia, AP 99.31 ± 0.03 against the paper's 99.32).

**Benchmark adapter** `tpnet_bench.py`. The released modules are imported unchanged.
- **Graph:** a bipartite temporal graph with an edge cascade → participant for every event, origin included (protocol F2). There are no features, so they are zero-padded to 172 dimensions as DyGLib does.
- **Training, validation and early stopping:**
  - These replicate the released loop for TPNet with `--use_random_projection --load_best_configs`.
  - Train edges are the train-split events.
  - Validation uses the validation-window events with the released random-negative AP/AUC criterion, patience 20 and 100 epochs, plus the 8 GPU-h budget.
  - The released per-epoch test and new-node evaluations are skipped, so test data is never touched during training.
- **Full-candidate scoring (the addition):**
  - The random projections are reset, as at the start of every released epoch.
  - Every event is streamed in time order through the released `update`, in batches of 200.
  - At each floors query the released backbone and link predictor score (cascade, v) for every candidate v, using only edges strictly before t.
- **Neighbour retrieval for scoring** uses a vectorised version of the released `recent` strategy. Each run asserts that it is identical to the released `NeighborSampler` on 5,000 random (node, time) pairs. It passed on Bluesky S on 2026-10-16.
- **Compatibility:** `CUBLAS_WORKSPACE_CONFIG=:16:8` is set as in the released script. duckdb 1.1.3 and pyarrow 12.0.1 were added to bm-tpnet for reading the tables.
- **`EVAL_PROBE`:** times full-candidate scoring on 200 test queries after one training epoch, then extrapolates to all floors queries. This is used to decide feasibility on the large tiers.
- **`SCORE_ONLY=1` (2026-11-08, leakage test).** Skips training and scores the checkpoint already in OUT. Before scoring it calls `torch.manual_seed(SEED)`, so every score-only run uses the same random-projection draw (the released code redraws it at each reset). Used by the leakage test (`opb leakage`). Released results are unaffected.
- **`NODES=n` (2026-11-08, leakage test).** Pads the node table to n rows. TPNet has one node per cascade, so a benchmark cut at time T_c has fewer nodes than the trained checkpoint. The padded nodes have no events. Used only by the leakage test (`opb leakage`).
- **Training-side leakage fix (2026-11-26; paper, Section 6.1).** Step A found three dependences of TPNet's training and checkpoint selection on data from the test window. (1) Validation negatives were drawn from every destination in the full data, including accounts that take part only in the test window (1,215 such accounts on Reddit S, 186 of them first seen after the cut); they are now drawn from the events before the test window. (2) The random projections were drawn over the whole node table from the global RNG, at construction and at every reset, so the number of future cascades changed every node's draw and every later random draw; each node's row is now drawn from its own generator keyed by (seed, reset index, row block), the module's own draws run on a forked RNG, and its MLP is re-initialised from a fixed stream. Same distribution, N(0, 1/dim) per entry. (3) The projection dimension used the total edge count; it now uses the events before the test window (the same value, 130 to 160, on every comparison tier). After the fix, step A finds every training and validation input identical between the full and the cut world on all four comparison tiers. Architecture, loss and hyperparameters are unchanged. Published TPNet results predate this fix and are re-run with it.
