# Benchmark changes to the official EvolveGCN release (IBM/EvolveGCN)

1. **Compatibility** (`utils.py:136`): `yaml.load(f)` became `yaml.load(f, Loader=yaml.FullLoader)`, because PyYAML ≥ 6 requires the `Loader` argument. No behavioural change.
2. Created the empty `log/` directory that `logger.py` writes to; the release does not ship it.
3. Compatibility (`logger.py:237`): `np.float` became `np.float64`, the same type; the alias was removed in NumPy 1.24.
4. **Benchmark adapter** `evolvegcn_bench.py`:
   - **Released pieces:** EGCN-O, `Link_Pred_Tasker`, Classifier, `Cross_Entropy`, `Trainer.run_epoch`, and the reproduced config `parameters_sbm_egcn_o.yaml`.
   - **Snapshots:** aggr_time = max(1 h, train window / 100), fixed before any result.
   - **Graph:** each event gives both directed edges. With one direction only, every participant has out-degree 0.
   - **Training:** samples come only from training-window snapshots.
   - **Selection:** the released target measure (MAP, which equals MRR with one target) under full ranking on 5,000 validation queries. The released dev pass scores all N² pairs.
   - **Scoring:** a query in snapshot k uses embeddings from snapshots up to k−1 only. The score is logit(link) − logit(no link).

**Change (3), 2026-10-21: empty label snapshots.** Training samples whose label snapshot window holds no edge are dropped.
- **Why:** this happens on the sparse Reddit S tier. The released `get_non_existing_edges` draws its negatives with `np.random.choice` over the label edges, which fails on an empty array.
- **Effect:** no other sample changes. The number dropped is logged.

**Change (4), 2026-10-22: empty label snapshots at scoring.** At scoring time only the node embeddings of `get_sample` are used, not its label negatives. When the label snapshot after a query is empty (late test queries on Reddit S), the released negative sampler fails, so it returns an empty negative set there. Training is unaffected.

**Change (5), 2026-12-01: resumable training for low-priority runs.** Active only when `OPB_CKPT` is set (`benchmark_build/preempt.py`). Unset, the adapter runs exactly as in v1.0.
- **What it saves:** after every epoch, the GCN tensors, the classifier, both Adam states, the released step counter, the selection state (best, patience counter, history), the trained hours and the RNG states. The state is small, and an epoch is about 6 minutes on Reddit M. The loader does not shuffle.
- **Stops:** a stop request during an epoch or a ranking pass exits at once with code 75. The run resumes from the last epoch end, so at most one epoch is redone. A state with `trained=True` is written after training, so a later restart only scores.
- **Test (Reddit S, budget 0.12 h):** one run went uninterrupted. A second was stopped during a validation ranking and again mid-epoch, and resumed each time (epochs 8 and 11). A restart in the trained state only scored.
- **EvolveGCN is not run-to-run deterministic on the GPU.** A second uninterrupted run differs from the first from the first validation on, by as much as the resumed run does. Validation MRR at epoch 6 was 0.00276, 0.00301 and 0.00284 for the two uninterrupted runs and the resumed one. Test Hits@100 was 1.75%, 1.96% and 1.85%. The test therefore checks the mechanics, not bit equality.
