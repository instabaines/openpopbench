# Benchmark changes to the official PMRCA release

1. **Environment**: `torch_geometric==2.6.1` is installed with `--no-deps` into `next_project/pydeps_pyg` and put on PYTHONPATH (model-env, torch 2.9.1). The code is unchanged.
2. **GPU**: run with `-gpu $CUDA_VISIBLE_DEVICES`, because `run.py:37` overwrites `CUDA_VISIBLE_DEVICES` with this flag (default 0, which belongs to another user).
3. **Benchmark adapter** `pmrca_bench.py`:
   - **Released pieces:** the loader, model, `train_epoch` and `test_epoch`, the released patience of 10, and the k-means `e_step` before every batch.
   - **Data:** train cascades followed by 2,000 validation cascades. The released time-ordered ratio split then gives exactly train / validation.
   - **Scoring:** the released forward pass on prefixes padded by one slot, because forward drops the last input position.
   - **Budget:** time budget, stopping the training loader mid-epoch.
   - **Smoke test (S, 2026-10-19):** all 77,249 queries; candidate counts equal the floors' n_candidates.
4. **Release cached GPU memory after validation (2026-11-04).** `pmrca_bench.py` calls `torch.cuda.empty_cache()` after each validation pass.
   - **Why:** on Reddit Mid seed 1 the released faiss GPU k-means (`e_step`, run before every batch) failed to allocate on the first batch after the epoch-0 validation pass (`StandardGpuResources: alloc fail`). It had run before every one of the epoch's batches without trouble. PyTorch's caching allocator still held the validation pass's blocks, which faiss cannot use.
   - **Why it is exact:** it only returns unused cached blocks to the driver. No tensor, random state or computation changes.
5. **Score-only mode and a smaller scoring batch (2026-11-07).** `SCORE_ONLY=<log of the training run>` skips training, loads the saved best checkpoint and reads the training history back from that log. `SCORE_QB` sets how many queries are scored per forward pass (default 32, as before).
   - **Why:** on Reddit M seed 1 (500k users) training and validation finished (one epoch, 24.9 h, checkpoint saved), then scoring 32 queries at once ran out of memory: the logits are 32 × 199 × 500k floats, and it needed 11.9 GiB more with 4.8 GiB free.
   - **Why it is exact:** the forward pass is computed row by row. The one term that spans the batch is the softmax shift by the batch maximum in the intention attention, and a softmax gives the same result for any constant shift, so the ranks agree up to floating-point rounding. The checkpoint, candidate sets and rank formula are unchanged.
6. **Resumable training for low-priority runs (2026-12-01).** Active only when `OPB_CKPT` is set (`benchmark_build/preempt.py`). Unset, the loop is the v1.0 loop.
   - **What it saves:** `_train_epoch_r` is the released `BaseRunner.train_epoch` with save points at batch boundaries. A save holds the model, the inner Adam state, the warm-up step counter of the released ScheduledOptim, the running loss and count sums, the selection state, the history and the RNG states. Further saves happen after the training phase of each epoch and at each epoch end. The loader does not shuffle, so a resume moves its batch counter past the batches already trained.
   - **Stops:** a stop request during training or scoring exits with code 75. A state with `trained=True` is written after training, so a later restart only scores.
   - **Bug found by the test and fixed:** the running sums are CUDA tensors and came back from the save on the CPU, so the first batch after a mid-epoch resume failed. They are now moved back to the GPU, which keeps the float32 sums exact.
   - **Test (Reddit S, batch 16, one epoch cut by a 0.25 h budget):** one run went uninterrupted. A second was stopped mid-epoch at batch 301, resumed, finished training and scored. A third start in the trained state only scored. All stops and resumes worked.
   - **PMRCA is not run-to-run deterministic on the GPU.** Two runs that were never stopped first differ at batch 22, before any stop. Scoring the same checkpoint twice gives 222 different ranks out of 53,805, with identical Hits@100 (3.02%). The test therefore checks the mechanics, not bit equality.
