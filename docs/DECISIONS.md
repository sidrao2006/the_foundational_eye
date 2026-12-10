# Decisions

The study design and architecture are in the claude.ai Doc (Study Overview, Study Design Discussion, Implementation Plan).
This file holds only what is open and the implementation choices that are not in the plan.

## Pending decisions (study owner)

The dataset confirmations wait until the pipeline runs end to end on the full data.

1. **Colour scans.** The decoder treats an image as NIR when it is greyscale or an RGB file whose three channels are identical; other RGB files are
   `visible_light` and left out. All 2,376 `iiitd_print_scan` files are RGB-mode and the sampled ones are real colour, as was one of two RGB images of
   `big_combined`; 955 RGB-mode `iiitd_new_normal` files decoded as greyscale. Choices: drop them (current) or convert to greyscale and keep them.
   The `decode_status` counts per dataset after the `crops` stage settle whether the check is right.
2. **Duplicates.** SHA-256 across all sources, first copy in config order kept. Confirm the counts and which datasets overlap once the full manifest exists.
3. **Dataset issues deferred:** sensors of `iiitd_new_normal`, `livdet_2025` and `big_combined`; the `big_combined` subject proxy (`subject_from_prefix`);
   PAI naming across datasets; the shared `iiitd` subject namespace.
   Two protocol consequences wait on it: P2 (unseen attack types) can leak a PAI across train and test when the same attack is spelled or sub-typed
   differently, so it needs a PAI-name to family mapping; and P3 (cross-dataset) has train and test subjects in common because `iiitd_cli` shares subjects
   with the other IIITD sets (one namespace), so shared-subject images may have to leave the training side.
4. **Claude Doc update, after 1 to 3 are confirmed.** Study Overview wording ("Notre Dame's own quality check" and "SegNet-based" should read: nested U-Net,
   quality checks from the Notre Dame paper), circle checkpoint 027, and the Implementation Plan's environment paragraph (Python 3.14, torch 2.14.1 on CUDA 13.0,
   every backbone loaded from its Hugging Face repository through timm or open_clip).

## To do or verify

* Full `crops` run: segmentation failure rates by dataset and PAI, then the QC contact sheets (`checks qc`) to look at.
* On the GPU: hooks for the L-size models, resources, smoke, the main runs; `torch.use_deterministic_algorithms(True)` may raise on a CUDA operation
  (the error names it; handled in `common/seeding.py`); L-BFGS at `tol_grad` 1e-6 in float32 may stop at `max_iter` (check the `converged` share in `fits.parquet`).
* Hook checks 1b to 1f ran on random input for DINOv2 B/14, DINOv3 L/16 and MAE B/16 (all exactly equal); the other models and the real-image `hooks` stage are still to run.
  `analysis` on real scores has not run.

## Implementation choices not in the plan

| Choice | Reason |
|---|---|
| Segmenter: Notre Dame HDBIF `irisRecognition`, used only to find the circles; the mask net serves the failure check. Failure rule (the paper's quality checks, 640 × 480 frame): pupil r ≥ 12, iris r ≥ 16, pupil/iris 0.1 to 0.8, centre offset ≤ 0.5 iris r, mask pixels ≥ 0.1 of the area between the circles. | The study needs a crop, not an iris code. |
| Circle network `resnet18-027-…` (the HDBIF Drive folder's), not the `1543` file the Notre Dame cfg names. | Higher validation IoU in its file name; the owner's spot check favoured it; the two agree to a median 2.5 px on 35 sample images. |
| Segmenter weights fetched by Drive file id into git-ignored `weights/segmenter/`, each checked against a pinned SHA-256; the unused BSIF filter is not loaded. | The weights are not in the Notre Dame repo; a swapped or truncated file would go unnoticed. |
| Every backbone comes from a Hugging Face repository, pinned to the SHA-256 the repository lists: timm's `vit_base_patch14_reg4_dinov2.lvd142m`, `vit_large_patch14_reg4_dinov2.lvd142m`, `vit_base_patch16_dinov3.lvd1689m`, `vit_large_patch16_dinov3.lvd1689m`, `vit_base_patch16_224.mae`, `vit_base_patch16_224.augreg_in21k_ft_in1k`; `timm/vit_base_patch16_clip_224.openai` (OpenAI CLIP), `laion/CLIP-ViT-L-14-laion2B-s32B-b82K`, `UCSC-VLAA/openvision-vit-large-patch14-224`. | One source with published file hashes, no gated downloads, no personal links. Against Meta's own files: MAE has identical tensors, DINOv2 B/14 identical outputs, DINOv3 L/16 outputs within 3e-3 (max abs, on scale 0.2) from implementation details. |
| One bicubic resize from the original to 224 px, grey 127 padding by whole pixels. | One resampling step keeps the crop's frequency content the same for every dataset. |
| Logistic probe follows scikit-learn's convention (balanced weights, L-BFGS strong Wolfe, standardisation folded in); matches scikit-learn to about 4e-6. | PyTorch has no logistic regression solver; a reference to check against. |
| OpenAI CLIP uses `ViT-B-16-quickgelu`. | Plain GELU gave a silent mismatch with the OpenAI weights. |
| Embedding points of CLIP-family models are stored as block −1 and never enter H1. | The projected embedding is not a block of the residual stream. |
| For the `patches` readout, H1's "final block" is the last block with patch results. | Keeps the test defined if a config restricts patch probes. |
| H3 rows store the task (`sensor`, `dataset`) in the `protocol` column; shuffled-label fits get a point estimate only. | The hypotheses table has no task column; H3 compares the real interval against the shuffle point. |
| `torch.use_deterministic_algorithms(True)` in probing. | Reproducibility. |
| A stopped probing run resumes only if the weights hash, the image count and a fingerprint of the probe settings, seed, images, splits and labels all match `state.json`. | Resuming after a change in any of them would mix blocks from two different runs; the error says to remove `state.json` to start over. |
| The MLP runs on the PAD splits of P1 and P2 only, on CLS and mean-patch at every block and on all-patch at 25, 50 and 75 % of the depth. | P3 splits are three of twenty; the MLP is a non-linear check of the logistic probe, not a hypothesis test. |
| The five MLP seeds train as one stacked network (`torch.func.stack_module_state` + `vmap`) with one Adam learning rate per seed; every seed keeps its own initialisation, data order, learning-rate schedule and best epoch, and matches a single-seed fit to about 1e-9 in the unit test. | One batched step replaces five, with the same results per seed. Logistic fits stay one by one: the L-BFGS line search differs per fit. |
| `fits.parquet` records an MLP's `seconds` as the batch time divided by the number of seeds. | The seeds share the run. |
