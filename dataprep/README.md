# dataprep

Turns the dataset folders into `manifest.parquet`: one row per image, with its dataset, sensor, subject, eye, attack
type (PAI) and label. It never changes an image and only reads file headers and file bytes (for the SHA-256).

Run: `python dataprep/run.py`. Steps in `config.yaml`: `explore`, then `manifest` and `characterise`.

| Step | Reads | Writes |
|---|---|---|
| `explore` | the source folders | `explore/report.md`, `files.parquet`, `folders.parquet`, `tokens.parquet` |
| `manifest` | `explore/files.parquet`, the folders, any metadata CSV | `manifest.parquet`, `explore/unmatched.csv`, `explore/duplicates.csv` |
| `characterise` | `manifest.parquet` | `confound_table.csv`, `images_per_subject.csv`; flags and `single_sensor_cell` in the manifest |

## Dataset rules (`datasets:` in config.yaml)

One entry per source folder. `dataset` groups sources into one study dataset; sources with the same
`subject_namespace` and subject ID are one person. A rule is: `path_pattern` (a regex over the path under `root`; its
named groups `sensor`, `pai`, `subject`, `eye` fill those fields), optional `metadata_join` (a CSV matched on file name
or path), `value_maps`, `constants`, and `subject_fallback` for sources with no subject ID. Order of application:
pattern groups, metadata join, value maps, constants.

## Duplicates

Images with identical bytes are found by SHA-256 across all sources. The first copy in config order is kept; later copies
get `duplicate_of` (the kept `image_id`) and the flag `duplicate`, and every later step ignores them. The config order
therefore decides which copy survives: put the large pooled datasets last.

## Checks

Unit tests: `checks/unit/test_explore.py`, `test_manifest.py`, `test_characterise.py` (a small fake folder tree each).
`check_channels: true` in the explore settings decodes colour images fully to see whether their channels are identical;
it is off by default.
