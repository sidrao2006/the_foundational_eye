# preprocess

Turns each manifest image into the 224 px greyscale crop every model sees: decode, segment, crop, save. One image at a
time, the same steps for every image. Run: `python preprocess/run.py` (steps: `crops`, later `ablation_crops`).

| Module | Job |
|---|---|
| `decode.py` | 8-bit greyscale from any file mode; colour images whose channels differ are marked `visible_light`; intensity mean and spread, sharpness, JPEG quality |
| `segment.py` | wraps the Notre Dame segmenter (not edited); applies the failure rule; maps both circles back to original pixels |
| `crop.py` | square of factor x 2r around the iris, grey padding by whole pixels, one bicubic resize to 224 |
| `process.py` | the loop over the manifest; writes the preprocess columns; resumes, checkpoints every `checkpoint_every` images |

An image is used by the study when it is a first copy (`duplicate_of` empty) and `decode_status` and `seg_status` are
both `ok` (`common/tables.py: included_images`). Failed images keep their status and reason and are reviewed by hand.
`sample_per_cell: N` processes only N images per dataset x sensor x class, for a small real-data run.

## Setup of the segmenter (once per computer)

1. `git submodule add https://github.com/CVRL/OpenSourceIrisRecognition third_party/OpenSourceIrisRecognition`, then check out
   commit `90a72ff` inside it.
2. Download the model weights from the links in `methods/HDBIF/Python/readme.md` into `models/` and `filters_pt/`
   of that folder (Notre Dame provides them on Box and Google Drive).
3. Set `segmenter.cuda` to match the computer (in `machine.yaml` under `preprocess:` on a laptop without a GPU).

## Checks

Unit tests: `test_decode.py`, `test_crop.py`, `test_backmap.py`, `test_segment.py` (the failure rule and back-mapping,
with a stand-in for the networks) and `test_preprocess.py` (a toy end-to-end run, resume and sampling).
The QC contact sheets (`checks qc`, with circles and crop box drawn) are the real-data check and come next.
