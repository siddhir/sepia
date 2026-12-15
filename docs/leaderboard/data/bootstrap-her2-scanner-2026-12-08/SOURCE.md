# HER2 scanner bootstrap source

These two reports are the unmodified output of `scripts/paired_bootstrap.py
--all-pairs` over the 22 models on the board, with no `--allow-*` or
`--skip-missing` option. They come from the H100 runs made by Oskar Thaeter
(Technical University of Munich) on the TUM-HER2-TwoScans release
(`SchuefflerLab/tum-her2-twoscans`); the per-bag predictions are in the archive `her2_twoscans_export_2026-12-08.zip`. `index.json` binds the
reports to their SHA-256 values, the archive's SHA-256, model run timestamps
and 2,000-draw bootstrap settings; `SHA256SUMS` covers this report bundle.

Each column has 200 slides, one per case, and ten bags per slide. The report
calls the unit `case`; the derived interval table uses the same term. Their
`pairs` arrays hold the 231 pairwise comparisons among the 22 models, with
Benjamini–Hochberg adjustment over those 231 pairs. These tests are not
consumed by the public leaderboard.

The scanner reports' pairwise tests do not represent cross-metric paired
uncertainty. Scanner-agreement QWK confidence intervals use 1,000 draws;
the reference-grade QWK intervals use separate 2,000-draw bootstrap streams.
