# preprocess

Turns each manifest image into the 224 px greyscale crop every model sees: decode, segment, crop, save. One image at a
time, the same steps for every image. Run: `python preprocess/run.py` (steps: `crops`, later `ablation_crops`).

| Module | Job |
|---|---|
| `decode.py` | 8-bit greyscale from any file mode; colour images whose channels differ are marked `visible_light`; intensity mean and spread, sharpness, JPEG quality |
| `segment.py` | wraps the Notre Dame segmenter (not edited); applies the failure rule; maps both circles back to original pixels |
| `weights.py` | downloads missing segmenter weights from the Notre Dame Drive folders and checks every file against its pinned SHA-256 |
| `crop.py` | square of factor x 2r around the iris, grey padding by whole pixels, one bicubic resize to 224 |
| `process.py` | the loop over the manifest; writes the preprocess columns; resumes, checkpoints every `checkpoint_every` images |

An image is used by the study when it is a first copy (`duplicate_of` empty) and `decode_status` and `seg_status` are
both `ok` (`common/tables.py: included_images`). Failed images keep their status and reason and are reviewed by hand.
`sample_per_cell: N` processes only N images per dataset x sensor x class, for a small real-data run.

## Setup of the segmenter (once per computer)

1. `git submodule add https://github.com/CVRL/OpenSourceIrisRecognition third_party/OpenSourceIrisRecognition`, then check out
   commit `90a72ff` inside it.
2. Nothing to download by hand. The first run fetches the mask network, the circle network named in `config.yaml` and the
   BSIF filter (loaded by the Notre Dame code, never used by the study) into `weights/segmenter/`, which is git-ignored and
   outside the submodule, and checks each against its SHA-256 in `weights.py`. A mismatch stops the run. If Drive refuses
   the download, fetch the files by hand from the links in the submodule's readmes into the same folder; the hashes still apply.
3. Set `segmenter.cuda` to match the computer (in `machine.yaml` under `preprocess:` on a laptop without a GPU).

## Checks

Unit tests: `test_decode.py`, `test_crop.py`, `test_backmap.py`, `test_segment.py` (the failure rule and back-mapping,
with a stand-in for the networks), `test_weights.py` (hash check and download, with a stand-in for Drive) and `test_preprocess.py` (a toy end-to-end run, resume and sampling).
The QC contact sheets (`checks qc`, with circles and crop box drawn) are the real-data check and come next.
