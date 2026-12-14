# Codebase review

The Streamlit workflow and the production pipeline have been reorganized into short modules. The existing launch path and programmatic pipeline entry point still work with the same arguments. Runtime settings share an estimation YAML file. Measurement uses row blocks to limit intermediate memory use, and material formulas share one implementation.

## Running the consolidated commands

The baseline wall-area command accepts `--threshold`, `--checkpoint`, `--depth-jump` and `--output`. Use `--count-missed` to score a missed wall as zero area. The existing depth-jump and Tversky commands still select their historical presets.

```powershell
.\venv\Scripts\python.exe scripts/validate_wall_area.py 1 903 --threshold 0.7
.\venv\Scripts\python.exe -m src.segmentation.evaluate --threshold 0.8
```

Calibration presets, dataset preparation helpers and wall-validation reports live under named subdirectories of `scripts/`. Training and evaluation share preprocessing under `src/segmentation/training/`.

## What is missing

| Gap | Current evidence |
| --- | --- |
| Reproducible setup | Windows setup and launch scripts now rebuild the local Python 3.14 environment. Dependencies for the app, tests and research scripts are declared. |
| Repeatable model setup | The two trained checkpoints are Git-ignored. Checksums are documented in the model README. The website fetches missing weights from the existing v1.0.0 release. MiDaS loads through PyTorch Hub using a floating repository reference. |
| End-to-end verification | A Windows CI workflow now runs the test suite. The production checkpoints remain local, so model-backed validation is a local check. A representative room photo with measured ground truth and a model-backed smoke test would make releases easier to verify. |
| Camera calibration for ordinary photos | The advanced settings use fixed focal lengths, image centre coordinates and a MiDaS factor. Different cameras, crops and image sizes need calibration or a known-size reference to keep the estimate meaningful. |
| Reliable quotes | Coverage, prices and labour rates are illustrative. The estimate has no purchase-unit rounding or locally maintained prices. |
| Project license | The tracked license file was empty. The owner still needs to choose and publish a license if they intend to grant reuse rights. |
| Repository-wide file limit | All 65 Python source files and all 20 test files are below 50 lines. 22 standalone research scripts still exceed the limit. They include distinct, data-dependent calibration experiments. |
