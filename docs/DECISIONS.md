# Decisions and open points

Things the implementation had to settle, with the reason, and the points that still need the study owner.

## Settled in the code

| Decision | Reason |
|---|---|
| Segmenter: Notre Dame `irisRecognition` is used unmodified, only to find the pupil and iris circles. The mask net serves the failure check (empty mask, visible-iris fraction); the matching filters are not loaded. Failure rule (the paper's quality checks, in the 640 × 480 frame): pupil r ≥ 12, iris r ≥ 16, pupil/iris ratio 0.1–0.8, centre offset ≤ 0.5 × iris r, mask pixels ≥ 0.1 × the area between the circles. | The study needs a crop, not an iris code. |
| Segmenter weights live in git-ignored `weights/segmenter/`, outside the submodule; `preprocess/weights.py` downloads missing files and checks each against a pinned SHA-256. | The weights are not in the Notre Dame repo. Inside the submodule they left it dirty, and a swapped or truncated file would go unnoticed. |
| One bicubic resize from the original to 224 px, grey 127 padding by whole pixels. | One resampling step keeps the crop's frequency content the same for every dataset. |
| Logistic probe follows scikit-learn's convention (balanced weights, L-BFGS strong Wolfe, standardisation folded into the weights). Verified against scikit-learn (max probability difference ≈ 4e-6). | A known reference to check against. |
| CLIP-family adapters use the **QuickGELU** variant for OpenAI CLIP (`ViT-B-16-quickgelu`). Hook check 1h compares the activation to the pretrained tag. | Plain GELU gave a silent mismatch with the OpenAI weights. |
| Embedding points (projected embedding of CLIP-family models) are stored as block −1 and are never part of H1. | The embedding is not a block of the residual stream. |
| H1/H2 decide on the per-image interval; subject-level intervals are reported beside them. A pass needs the upper bound of the paired difference below zero **and** a point gap of at least 2 percentage points. | As in the plan. |
| For the `patches` readout, H1's "final block" is the last block that has patch results. | Patch probes run on every block; if a future config restricts them, this keeps the test defined. |
| H3 rows store the task name (`sensor`, `dataset`) in the `protocol` column. | The hypotheses table has no task column; the tasks only run under P1. |
| Bootstrap strata: per image, the true class (bona fide/attack for PAD, the class for sensor and dataset). | Keeps class proportions in every resample, as Anand et al. do. |
| A protocol figure for P2 and P3 is the mean over held-out PAIs or datasets, recomputed inside each resample (NaN sets are skipped). | As in the plan. |
| Shuffled-label fits get a point estimate only, no interval. | H3 compares the real interval against the shuffle point. |
| Probing uses `torch.use_deterministic_algorithms(True)`. | Reproducibility; see the caveat below. |

## Caveats to watch on the first GPU run

* **Deterministic algorithms** may raise on some CUDA operations that have no deterministic version. This could not be
  tested without a GPU. If it happens, the error names the operation; tell me and it will be handled in one place
  (`common/seeding.py`).
* **L-BFGS convergence.** `tol_grad` 1e-6 in float32 is strict; many fits may stop at `max_iter` 500. Each fit records
  `converged` in `fits.parquet`; check the share before reading results.
* **Weight pins.** `dinov3_b16` has no pin and no file yet. OpenCLIP and OpenVision pins come from the Hugging Face
  listing and are verified by the first hook run (a mismatch stops the run with both hashes shown).
* **Segmenter weights.** Notre Dame's `cfg.yaml` names `resnet18-1543-…`; the HDBIF Drive folder ships
  `resnet18-027-…` instead. Both files are present and structurally identical. The config uses 1543, as the
  published cfg does; both files are pinned in `preprocess/weights.py`, so switching is one line in `preprocess/config.yaml`. See `preprocess/README.md`.

## Open points for the study owner

1. **Colour scans (data finding).** Only datasets outside `extra/` are used. The decoder treats an image as NIR when it is
   greyscale or an RGB file whose three channels are identical; an RGB file whose channels differ is `visible_light` and is
   left out. On the real 42-image sample, every sampled `iiitd_print_scan` image (all 2,376 files of that dataset are
   RGB-mode) was `visible_light`, as was one of two RGB images of `big_combined`; `iiitd_new_normal` has 955 RGB-mode
   files that decoded as identical-channel greyscale. If these scans are not colour, the check is wrong and the rule
   should change; if they are, the choices are to drop them (current) or convert to greyscale and keep them.
   A full-dataset count of `decode_status` by dataset (run `preprocess`, read the manifest) settles it. Awaiting the owner's confirmation.
2. **Segmenter circle weights**: 1543 (cfg) or 027 (HDBIF folder)? On the 35 usable sample images, with the full failure rule, neither fails any image and
   they agree closely (median iris-centre difference 2.5 px, 95th percentile 7.4 px, one image at 15 px, against an iris radius of about 130 px in the
   640 × 480 frame). Ground truth is not available, so the numbers show agreement, not which is more accurate. Proposed: keep 1543. Rerun
   `python -m checks.compare_circle_weights <manifest>` on the full data to confirm. Awaiting the owner's confirmation.
3. **DINOv3 B/16 weights.** The owner has access. The file is downloaded on the workstation from the owner's own link and
   its SHA-256 is added to `probing/config.yaml` as the pin (nothing needs to be shared; see `docs/RUNBOOK.md`).
4. **Dataset issues deferred by request:** sensors of `iiitd_new_normal`, `livdet_2025`, `big_combined`; the
   `big_combined` subject proxy; PAI naming across datasets; the shared `iiitd` subject namespace.
5. **Figure 1** (pipeline diagram) is taken from the study overview and is not generated by code.
