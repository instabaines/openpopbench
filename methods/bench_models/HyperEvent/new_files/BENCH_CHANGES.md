# Benchmark changes to the official HyperEvent release (jianjianGJ/HyperEvent @ 148fca7)

The G-repro run used the unmodified `train_evaluation_tgb.py --dataset tgbl-wiki` and scored test MRR 0.8098 against the leaderboard's 0.810.

**Benchmark adapter** `hyperevent_bench.py`. The released modules are imported unchanged: `get_segment`, `get_x_y`, `load_ns_eval`, `SequenceClassifier` and the train/eval steps.

1. **Graph:** an edge cascade → participant for every event, in the floors' event order.
2. **Config rule**, fixed before any result: each tier uses the `config_tgb.yaml` block of the TGB dataset nearest in edge count, on a log scale. Bluesky S maps to tgbl-review, Telegram to tgbl-coin. The tgbl-wiki block (one validation segment) made every validation pass on S take 360k sequential steps.
3. **Validation negatives:** 20 uniform participants per validation edge, fixed seed. 20 is `load_ns_eval`'s count for a dataset it does not know, and TGB ships no negative files for this data.
4. **Scoring:**
   - The adjacency table is streamed with the released update rule. Each run asserts it is identical to the released validation snapshot; this passed on S.
   - Each query uses the state after all earlier events in stream order. `get_x_y` builds the released features for every candidate, and the two rows it updates in place are restored after each chunk.
   - Queries follow the 10% query subsample (paper, Section 3.4).
5. **Environment:** duckdb and pyarrow were added to bm-tncn.

## (4) SCORE_ONLY and (5) optional logit ranking, with a tie check (2026-10-30)

- `SCORE_ONLY=1` scores the saved best checkpoint (`hyperevent_seed<s>.pth`) without training. `TRAIN_HOURS` carries the original training time.
- `LOGIT=1` ranks by the classifier logit instead of the sigmoid output. The order is the same; it only matters if float32 saturates the sigmoid. It is off by default.
- **Tie check:** 200 test queries, Bluesky S, seed 1, run with `EVAL_PROBE`.
  - 35% of queries have at least one candidate tied with the target under the logit, and also 35% under the sigmoid.
  - No candidate scores sigmoid = 1.0.
  - So the ties are not numerical. HyperEvent gives identical features to candidates with no neighbourhood around the cascade, and so gives them identical scores. Ties count half, as for every method.
  - No rescoring needed.

- **Tuning check (2026-11-13; paper, Appendix F.3).** Environment overrides of the hyperparameters listed there; when unset, every value equals the released run.

- **Change (6), 2026-12-01: resumable training and scoring for low-priority runs.** Active only when `OPB_CKPT` is set (`benchmark_build/preempt.py`). Unset, the adapter runs exactly as in v1.0.
  - **Training:** a save at every epoch end holds the model, the Adam state, the selection state, the history, the trained hours and the RNG states. A stop request during an epoch exits with code 75, and the run resumes from the last epoch end. A state with `trained=True` is written after training.
  - **Scoring:** scoring streams events through the adjacency table. A save holds that table, the stream pointer, the next query and the ranks so far, so a stop during scoring loses at most the time since the last save.
  - **Test (Reddit S, sub10 queries, budget 0.12 h):** one run went uninterrupted. A second was stopped mid-epoch and again during scoring at query 1,671 of 7,713, and resumed each time. The training loss and validation MRR of both epochs are identical to every digit. The uninterrupted run crossed the time budget after epoch 1 and the resumed run after epoch 2, so the two scored different checkpoints. A third run scored the resumed run's checkpoint without interruption. Its 7,713 ranks equal those of the interrupted scoring.
