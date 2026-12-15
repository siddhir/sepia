# Sepia benchmark

Sepia evaluates frozen pathology encoders on immunohistochemistry images.
The main leaderboard covers 22 performance columns. The HER2 cross-scanner
robustness leaderboard uses the equal-weight mean rank of GT450 reference-grade
QWK, AT2 reference-grade QWK, cross-scanner agreement QWK, and own-slide
Recall@1. The main and cross-scanner rankings share the GT450 and AT2 grading
columns.

[Open the leaderboard](leaderboard.md){ .btn .btn-primary }
[Run the benchmark](running.md){ .btn .btn-neutral }
[Add your model](adding_a_model.md){ .btn .btn-neutral }

## Try a synthetic run

```bash
make install
uv run python leaderboard/benchmark.py --config_path leaderboard/configs/master_fake.yaml --dataset mihic --model tiny_backbone
```

The [quickstart](quickstart.md) walks through the first run. For real data,
see [dataset setup](running.md) and [HER2 results and tile access](running.md#her2-cross-scanner-robustness).

| If you want to | Please read |
|---|---|
| Know each dataset | [Datasets](datasets.md) |
| Know how each task is trained and scored | [Tasks](tasks.md) |
| Read the board | [Leaderboard](leaderboard.md) |
| Read a result file | [Results format](results_format.md) |
| Add a model | [Adding a model](adding_a_model.md) |
| Get your model onto the board | [Contributing](../CONTRIBUTING.md) |

## Acknowledgements

The datasets are the work of the groups cited on the
[Datasets](datasets.md) page and in each dataset's card, and are reused
under the licences listed there. The models are the work of their
providers, named on the leaderboard. **If you plan to use `sepia` in
your work, please cite the authors of the corresponding datasets.**

GENCI allocation 2026-A0201012519 provided access to IDRIS's Jean Zay
supercomputer. Oskar Thaeter (Technical University of Munich) supplied the
H-Optimus-1 and RudolfV-2 evaluations and the H100 ADEL and HER2 results.

## Licence

This repository is released under CC BY-NC 4.0; the
full text is in [LICENSE](../LICENSE).
**Model weights and datasets keep their own licences and access terms, set by their providers.**
