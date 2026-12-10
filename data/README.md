# External data only

Do not place MIMIC-CXR images or the PromptMRG annotation in this repository.
Point `GEOPLAN_ANN_PATH` and `GEOPLAN_IMAGE_ROOT` to external assets.

The release does not redistribute dataset identifiers. The included
`protocol/locked_val_sample_v1.json` contains only the canonical `0..2129`
validation indices for all 2,130 image-report entries. It defines the row
order used for validation evaluation.
