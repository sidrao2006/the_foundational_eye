# Handoff notes for a new session

What a new session needs that is not obvious from the code, `ARCHITECTURE.md`, `DECISIONS.md` or `RUNBOOK.md`.
The study design itself is in the claude.ai Doc "Layer-wise probing of frozen foundation models for iris PAD"
(Study Overview, Study Design Discussion, Implementation Plan tab).

## Rules from the owner

* **Data never leaves the owner's computer.** The assistant never opens or views an image. It may run scripts on the
  device that read the data, and look at aggregate characteristics only (counts, header fields, hashes, statistics).
  It must not process images or datasets on its own servers. Contact sheets (`checks qc`) are written for the owner to look at.
* **Workflow, module by module:** write the code, make it run and correct on very small synthetic tests (one or two
  instances), test on real data on the laptop, then the owner runs the GPU stage on the workstation (the assistant cannot
  reach it and must give exact commands). At each gate explain the tests and give a code overview.
* **Code style:** clean and concise, self-explanatory, few comments; the owner wants to understand every part.
  Each package is configured only by its own YAML (no CLI arguments), run with `python <package>/run.py`.
* **Project instructions:** at the start of a session read the recent commits; at the end explain what changed,
  the decisions, and what is pending; leave a valid, tested state and commit.
* **Git:** remote `https://github.com/sidrao2006/the_foundational_eye.git`; sign off as Aneesh Rao <sidrao2006@gmail.com>
  (`git commit -s`, no assistant co-author line). The sandbox cannot push (no credentials): the owner runs `git push -u origin main`.

## Owner's decisions so far

* Only datasets outside the `extra/` folder are used. `big_combined_db` is **not** excluded. The synthetic and the other IIITD sets are not available.
* Duplicates are found by SHA-256 across sources; the first copy in config order is kept.
* Dataset issues are **deferred**: sensors for `iiitd_new_normal`, `livdet_2025`, `big_combined`; the `big_combined` subject proxy
  (`subject_from_prefix` flag); PAI naming differs across datasets; the shared `iiitd` subject namespace.
* The owner believes all images are NIR. The decoder disagrees for `iiitd_print_scan` (see `DECISIONS.md`, open point 1); unresolved.
* Circle weights: the owner found `resnet18-027-…` working better on a spot check (image `big_combined__96ebf62bad0dacd1`); the config still says 1543.
  **Not changed yet; the owner said not to change anything until they decide.** Across the 35-image sample the two agree closely (median iris-radius difference 1.2 px).
* DINOv3: the owner has access links. B/16 is downloaded on the workstation and its SHA-256 becomes the pin.

## The Notre Dame segmenter weights (for manual verification)

The `cfg.yaml` of HDBIF, ArcIris and TripletIris names `resnet18-1543-0.047488-maskIoU-0.934494.pth`, but the HDBIF Drive folder
(id `1GU3jccid9ljghZrV5CvcLY4xuhWSaEsM`, linked from `HDBIF/Python/readme.md`) ships `resnet18-027-0.008222-maskIoU-0.967159.pth`.
The 1543 file is in the ArcIris folder (`1TrDiqw5-JyIIP9pEwB742yNwjg-IeN3j`) and the TripletIris folder (`1Ek3YA7JJEcqlfp1V9uz2xfX3kBCeVRPZ`).
The two files have identical state-dict structure (136 tensors). The numbers in the file names (epoch, loss, mask IoU) are read from the
names only, not verified. These hashes are pinned in `preprocess/weights.py` and checked at every start (manual check: `shasum -a 256`):

```
76b0fb5f70390c70b72d30e90ecf5711f2d6624db4e885d15b142cdf98470965  nestedsharedatrousresunet-006-0.028214-maskIoU-0.938446.pth
89fcd3879d78b44e3a6bb3baec40bf7ec902b249e6b794a88e3af8aa229e2815  resnet18-027-0.008222-maskIoU-0.967159.pth
aa333cbdd321785b10feedf41d9608d14d73fcf900b627b0611f08e69a1cad64  resnet18-1543-0.047488-maskIoU-0.934494.pth
```

How the segmenter is used: `fix_image` pads to 4:3 with grey 127 and resizes to 640×480; the circle ResNet18 predicts the pupil and iris circles;
the mask net is used only for the failure check (empty mask, visible-iris fraction); the BSIF matching filters are not loaded (a subclass in `segment.py` skips them). Circles are mapped back to original pixels.

## Real-data facts found (aggregates)

* Manifest rows by dataset (before the duplicate filter): big_combined 78,421; iiitd_cli 6,583; iiitd_new_normal 6,022; cmbd 2,660;
  iiitd_print_scan 2,376; iiitd_print_capture 2,204; livdet_2025 1,352.
* A stand-in test of the splits on the real manifest (assuming every image decoded and segmented): 35,362 images, 4,407 subjects, five balanced P1 folds;
  P3 skips `cmbd`, `iiitd_new_normal`, `iiitd_print_capture` (one class only). These numbers will change after preprocess.
* `iiitd_print_scan`: all 2,376 files are RGB-mode and the sampled ones are real colour, so they are marked `visible_light` and excluded.
  `iiitd_new_normal` has 955 RGB-mode files that decoded as identical-channel greyscale.
* On the 42-image real sample (`runs/sample_v1`, 35 segmented ok, hook checks passed with zero difference for random_b16, dinov2_b14, clip_b16, augreg_b16, mae_b16):
  the segmenter's median pupil/iris centre offset is 0.047 of the iris radius.

## State of the sandbox that is not in git

* `machine.yaml` (git-ignored) holds the sandbox's own paths (runs under `$HOME/scratch/runs`, MAE weights in `$HOME/scratch/models`); the owner writes their own.
* `runs/sample_v1` (in the code folder, git-ignored) is the 42-image sample run; a copy with crops lives in the sandbox scratch folder.
* Sandbox environment: a Linux VM with a Python 3.10 venv at `$HOME/venv` (torch 2.8.0, CPU only), 180 s per command, may be rebuilt: `pip install -r requirements.txt && pip install -e . --no-deps`.
  Deleting files in the connected folder needs a one-time permission per session. Tests that delete buffers must write outside the mounted folder.
* The Notre Dame weights live in `weights/segmenter/` (git-ignored, outside the submodule, so the submodule stays clean);
  `preprocess/weights.py` downloads missing ones from Drive by file id and checks the pinned SHA-256 at every start. The download was tested on a real Drive into an empty folder (all three files, hashes matched).

## Not verified yet

* Anything on a GPU: hooks for L-size models, resources, smoke, main runs. Smoke on real crops was too slow on CPU; resume equality is covered by the synthetic test.
* `torch.use_deterministic_algorithms(True)` on CUDA; L-BFGS reaching `tol_grad` 1e-6 in float32.
* OpenCLIP and OpenVision weight pins (taken from the Hugging Face listing); `dinov3_b16` has no pin.
* `analysis` has only been run on a tiny synthetic study, not on real scores.
