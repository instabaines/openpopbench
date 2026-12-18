# Benchmark changes to the official ReaRec release (TangJiakai/ReaRec @ 7f46432)

1. **Data:**
   - Software comes from Amazon-Reviews-2023 (Hugging Face, McAuley-Lab), using the raw reviews, the metadata and the official 5-core timestamp splits.
   - The released notebooks `dataset/src/Software.ipynb` and `amazon_remap.ipynb` were run as scripts, with their code cells in order.
   - The only edit: `amazon_remap.ipynb`'s domain list became `['Software']`, because the other three domains are not downloaded.
2. **G-repro command:** `main.py --model_name PRL --dataset Software --path ../dataset/processed --gpu $CUDA_VISIBLE_DEVICES`, with released defaults otherwise. `--gpu` sets `CUDA_VISIBLE_DEVICES`; its default is "" (CPU).
3. **Target:** paper Table 2 (arXiv 2503.22675), ID-based SASRec+PRL on Software: N@10 0.0739, N@20 0.0949, R@10 0.1488, R@20 0.2324.
4. **User ids:** the released remap notebooks leave Amazon `user_id` as strings, but `BaseReader` converts the column to an integer tensor (TypeError). `bench_encode_users.py` encodes users as consecutive integers. The models and runner never read `user_id`, so no computation changes.
5. **Release bug** (`src/models/PRL.py`, `loss`): `cl_loss` is assigned only when the batch has a second, noise-augmented view. During the warm-up epochs (`epoch <= warmup`, default 2) the noise factor is 0, so no second view exists and the first epoch crashed with UnboundLocalError. The fix initialises `cl_loss = 0`. Epochs with two views are unchanged, and warm-up epochs get no contrastive term, as the gating intends.

**Change (2), 2026-10-25: chunked validation.** With `CHUNKED_EVAL=1`, used from Bluesky M upward, validation runs batch by batch.
- **Why:** the released `BaseRunner.predict` stacks the full [validation rows × items] score matrix on the GPU. That is 26 GiB on Bluesky M, and hundreds of GB on Reddit L.
- **What it does:** each eval batch goes through the same predictions and the same metric functions (`utils.metrics`). Per-row sums are accumulated, and the released 4-decimal rounding is applied once at the end.
- **Check:** on random scores (3,000 × 5,000) it is identical to `evaluate_method` on the full matrix.
- **Also added:** `EVAL_BATCH` (memory only) and `BATCH` / `MAX_EPOCHS` for the one-epoch rule at scale (paper, Section 4.4).

## (3) Score-only from a saved checkpoint, and the scoring batch (2026-10-29)

`SCORE_ONLY=1` skips `runner.train` and loads the released best checkpoint (`model_path`). This is used when training and validation completed but our scoring step failed. `TRAIN_HOURS` records the hours of the original run. `QB` sets the scoring batch (memory only; default 256). On Reddit L, 256 queries × 6.9 M item logits ran out of memory after a 61 h epoch.

- **Tuning check (2026-11-13; paper, Appendix F.3).** Environment overrides of the hyperparameters listed there; when unset, every value equals the released run.

## (4) Resumable training for low-priority runs (2026-12-01)

Active only when `OPB_CKPT` is set (`benchmark_build/preempt.py`). Unset, `runner.train` is the released loop and nothing changes.

- **What it does:** `train_r` and `fit_r` are the released `BaseRunner.train` and `BaseRunner.fit` (default `test_epoch` and `check_epoch`, which do nothing), with saves added. A save holds the model, the Adam state, the epoch, the batch, the epoch's losses so far, the validation history that drives early stopping, the trained hours and the RNG states. The released best model (`model_path`) is saved as before.
- **When:** at a batch boundary or at an epoch end, when SIGTERM or SIGUSR1 arrives (then exit 75), and every `OPB_CKPT_EVERY` seconds. A state with `trained=True` is written after training, so a later restart only scores.
- **On resume:** the RNG state at the start of the epoch is restored, the shuffled loader is re-created and the batches already done are skipped. Then the RNG state at the stop point is restored. The skip time does not count against the budget.
- **Test (Bluesky S, 3 epochs, batch 512 for memory on a shared GPU).** One run went uninterrupted. A second was stopped at epoch 1 batch 1,222 and at epoch 3 batch 804, and resumed each time. Both ran 10,410 batches, none repeated or skipped. Epoch losses, validation NDCG@20 at every epoch and the ranks of all 77,249 queries are identical. 6 of 10,410 per-batch losses differ in the last float32 digit (epoch 3, the noise-augmented epochs, including stretches before any stop), with no drift after them. A restart from the trained state only scored, with identical ranks.

## (5) Progressive-learning loss one reasoning step at a time (2026-12-03, memory only)

Active only with `CHUNKED_PL=1`. Unset, the released `PRL.loss` runs, and every v1.0 result was produced without it.

- **Why.** The released loss builds the logits of every reasoning step over every item at once ([B, T, N]), plus a scaled copy and the softmax kept for the backward pass. On Bluesky M at p_f 0.35 (release v1.0), one batch late in epoch 2 asked for 7.6 GiB more than the 44 GiB A40 had. The failure was deterministic: a retry from the same save failed the same way.
- **What changes.** Each step's cross-entropy is summed under gradient checkpointing, so its logits are rebuilt in the backward pass instead of kept, and the sum is divided by the number of non-ignored rows. That is the released mean over the B×T rows. The main loss and the contrastive loss are the released code, copied unchanged.
- **Exactness check (synthetic, up to 256 × 3 × 200,000).** With some ignored labels and both views active, the loss is equal to every printed digit and the gradients differ by at most 3×10⁻⁷ relative, which is float32 rounding. The loss's extra memory fell from 1.91 GiB to 0.72 GiB at that size.
- **Training check (Bluesky S, 3 epochs, batch 512, against the uninterrupted released-loss run).** The run with the change was also stopped mid-epoch and resumed. Per-batch losses agree to a median relative difference of 6×10⁻⁶ in epoch 1, which grows to 1.6×10⁻³ by epoch 3 because rounding differences compound. Epoch-mean losses agree to four or more digits. Test Hits@100 was 26.65% against 26.70%, and MRR 0.04865 against 0.04878. The change moves the result by float-order drift only.
- **Used for:** ReaRec Bluesky M at p_f 0.35 (release v1.0), resumed in epoch 2 from the save made before the failure.
