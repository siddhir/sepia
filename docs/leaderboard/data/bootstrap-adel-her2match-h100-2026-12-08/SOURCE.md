# ADEL and HER2Match bootstrap reports

These reports give the test-set intervals of the ADEL and HER2Match
columns. They were computed from the per-slide predictions of the H100 runs
made by Oskar Thaeter at the Technical University of Munich, whose results
are under `data/out/results/adel/`. The same runs score the two
TUM-HER2-TwoScans scanner columns. `index.json` records the
SHA-256 of the prediction archive `her2_twoscans_export_2026-12-08.zip`, of its manifest and of its
checksum list, and binds each report to its SHA-256 and to each model's run
timestamp. `SHA256SUMS` covers every file in this directory.

The reports are the unmodified output of `scripts/paired_bootstrap.py
--all-pairs` over the 22 models on the board, with no `--allow-*` or
`--skip-missing` option. Each `<column>_replicates/` directory holds the
replicate scores (`replicates.parquet`), the cohort-wide resampling counts
(`counts.npy`) and the resampling unit (`units.json`).

Both reports use 2,000 percentile-bootstrap replicates at seed 0 and
condition on fitted heads and fixed partitions. ADEL has 416 slide units,
but patient identifiers are unavailable, so patient-level independence is
unverified. HER2Match has 17 verified slide units. These are per-column
confidence intervals, not paired significance tests.

`docs/leaderboard/data/test_intervals.csv` takes the ADEL and HER2Match
rows from these reports. To rebuild it, or to check it with `--check`:

```bash
uv run python -m docs.leaderboard.build_intervals \
  --interval-ledger docs/leaderboard/data/interval-ledger-2026-11-30/intervals.csv \
  docs/leaderboard/data/bootstrap-her2-scanner-2026-12-08 \
  docs/leaderboard/data/bootstrap-adel-her2match-h100-2026-12-08
```
