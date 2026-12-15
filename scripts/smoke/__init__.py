"""Per-model and per-task checks, exposed by `scripts.smoke_all`.

`models` checks loading, transforms and forwards; `tasks` checks
build, backward and metrics on synthetic data with `tiny_backbone`.
`result` collects failures without aborting the remaining checks.

These checks complement the end-to-end pair in `scripts.setup.smoke_test`.
"""
