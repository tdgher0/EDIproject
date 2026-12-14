# Model checkpoints

Place the production weights at these paths before running the estimator.

- `models/checkpoints/best_model.pt` for wall segmentation.
- `models/checkpoints/opening_augmented_best_model.pt` for door and window segmentation.

The checkpoints are Git-ignored. The website downloads missing production weights from the [v1.0.0 release](https://github.com/tdgher0/EDIproject/releases/tag/v1.0.0) and verifies the checksums below. MiDaS is loaded through PyTorch Hub on first use and needs network access unless the model is already cached.

## Checkpoint verification

| File | SHA-256 of the validated local checkpoint |
| --- | --- |
| `best_model.pt` | `50c0b45a76c2fbdf9340aaa71166238ccd34456d637d85f3297e206e0600f458` |
| `opening_augmented_best_model.pt` | `2646e3834c4ff81b2fb2d4a781fb97401e2f6de151c185b30adfd5a5adb09cee` |
