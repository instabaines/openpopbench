# FEARec (sudaada/FEARec @ 5e98f45): changes for G-repro and the benchmark

1. **Incomplete release.** The bundled `recbole/model/sequential_recommender/__init__.py` imports `cl4srec.CL4SRec`, but `cl4srec.py` is not in the repository, so the code cannot start. The import line is commented out. FEARec (`fearec.py`) does not use CL4SRec.
2. **Data.** `dataset/Amazon_Beauty/Amazon_Beauty.inter` was rebuilt from the Amazon 2014 `ratings_Beauty.csv`, because RecBole's S3 bucket returns AccessDenied. See `GREPRO_PLAN.md`, data notes.
3. **Command** taken verbatim from `fearec.sh`. It includes the release's own `lmd=0.1` token without `--`.
4. **seaborn and matplotlib installed.** `quick_start.run_recbole` imports them to plot item embeddings *before* the test evaluation, so the first full run (149 epochs) crashed without a test result.
5. **Benchmark adapter** `fearec_bench.py`:
   - **Released pieces:** the vendored RecBole 0.2.1 pipeline and trainer, with `seq.yaml`, `FEARec.yaml` and the `fearec.sh` flags.
   - **Data:**
     - Each train cascade is a user.
     - Two hold-out events (token BENCH_HOLDOUT) are appended to each cascade, so the released leave-one-out split takes only them and every real event is a training target.
     - The 5-core filters are off, and `bench.item` lists every participant.
     - Each run gets its own data_path, because `semantic_augmentation.npy` is cached there.
   - **Selection:** Recall@10 under full ranking on 5,000 validation queries.
   - **Scoring:** `full_sort_predict` over the full candidate set.
   - The embedding plot in quick_start is skipped.
6. **Resumable training for low-priority runs (2026-12-01).** Active only when `OPB_CKPT` is set (`benchmark_build/preempt.py`). Unset, the adapter runs exactly as in v1.0.
   - **Shuffle replay:** the released RecBole dataloader shuffles the training data in place, and each shuffle permutes the previous order. The adapter tracks the cumulative permutation and restores it on resume, together with `same_target_index`.
   - **What it saves:** `_train_epoch_r` is the released `_train_epoch` with save points at batch boundaries. A save holds the model, the Adam state, the epoch, the batch, the cumulative order, the early-stopping state (start epoch, current step, best validation score and result, loss history, saved model file) and the RNG states. Saves also happen at every epoch end, unless early stopping has ended the run.
   - **Stops:** a stop request exits with code 75 at the next batch boundary. A state with `trained=True` is written after training, so a later restart only scores.
   - **Cache:** `PREP_ONLY=1` exits after `data_preparation`, so the semantic-augmentation cache can be built once on the CPU. Reddit M needs about 12 hours for it, and a queued job then loads it instead of rebuilding it after every preemption.
   - **Test (Bluesky S, budget 1.0 h, three epochs):** one run went uninterrupted. A second was stopped at epoch 0 batch 302 and at epoch 1 batch 205, and resumed each time. A final restart in the trained state only scored. All 20,820 per-batch training losses and all 77,249 ranks are bit-identical between the two runs.
