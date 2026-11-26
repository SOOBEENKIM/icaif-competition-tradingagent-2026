# Preserved Diffolio v6 DIV

Frozen v6 results are unchanged. Runtime code, four selected checkpoints, their mean heads, calibration and SHRINK forecasts are preserved here with original hashes. No new Diffolio fit.

`runtime/predictor.py` takes (1,63,30,11) asset and (1,63,8) market arrays. Its `common.py` points to this bundle; only paths changed. `historical_sources` records original source, including old paths; those archived scripts are not the current launcher. See `preservation_manifest.json` for the exact source/destination map.

Previous revisions are in the system Trash, not permanently erased. Full cash, equal stock weight, equal cash/stock weight, trend, stock-only and matched exposure comparison accounts are in the preserved benchmark catalog.

Current corrected predictor input is `inputs/diffolio_features.npz`; the frozen account engine uses `inputs/features.npz` for past prices/history. Import `models.diffolio_v6_DIV.runtime.predictor.CorrectedDiffolio` after adding the project root to Python search paths. Both models can load in one process without common/predictor module collisions.

Read-only independent verification, with no LightGBM dependency: `.venv-model-comparison/bin/python models/diffolio_v6_DIV/verify.py`.
