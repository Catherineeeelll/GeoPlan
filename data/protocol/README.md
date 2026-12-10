# Locked protocol manifest

The complete validation and test manifests are included at:

`data/protocol/locked_val_sample_v1.json`

`data/protocol/locked_test_sample_v1.json`

Required minimal format:

```json
{
  "split": "val",
  "sample_unit": "image_report_entry",
  "indices": [0, 1, 2]
}
```

The files contain the complete 2,130-entry validation and 3,858-entry test
canonical annotation orders. They contain only integer row indices: no dataset
identifiers, image paths, or report content. Training, calibration, and
checkpoint selection use training and validation data. Final test evaluation
requires a validation candidate lock, matching checkpoint and threshold-policy
paths, and a matching checkpoint configuration. Stage-C evaluation also checks
the threshold policy against the policy stored in the checkpoint.
