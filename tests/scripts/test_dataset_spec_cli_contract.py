"""Every flag a `DatasetSpec` passes must be an option the command accepts.

`rumc_pdl1` and `rumc_nuclei` both passed `--task <cohort>` to their
`download` subcommand. `--task` is real, but it belongs to `preprocess`,
which works from the raw Zenodo release; `download` reads an
already-preprocessed Hub mirror and picks the cohort with `--repo-id`. Both
invocations therefore died with typer's "No such option: --task" and neither
cohort was ever fetched.

Nothing caught it because the failure is one subprocess exiting non-zero
inside a thread, hours into a cluster job, with the cohort's directory simply
never created -- the same shape as a dataset missing from `DATASET_SPECS`
altogether, which `scripts/setup/datasets.py`'s own docstring warns "is not
an error anyone sees at setup time".

This asserts the contract statically, by introspecting each command's
signature: no downloads, no network, no cluster.
"""

import ast
import importlib.util

import pytest

from scripts.setup.datasets import DATASET_SPECS


def _module_and_subcommand(spec) -> tuple[str, str | None]:
    """Split `["-m", "pkg.mod", "download", "--flag", "v"]`."""
    args = list(spec.module_args)
    assert args[0] == "-m", f"{spec.name}: expected a `-m module` invocation"
    module = args[1]
    rest = args[2:]
    subcommand = rest[0] if rest and not rest[0].startswith("-") else None
    return module, subcommand


def _flags(spec) -> list[str]:
    """The long options the spec passes, `--output-dir` style."""
    return [a for a in spec.module_args if a.startswith("--")]


def _command_name(node: ast.FunctionDef) -> str | None:
    """The CLI name of an `@app.command()`-decorated function, or None.

    typer derives the name from the function, replacing underscores with
    hyphens, unless the decorator passes `name=`.
    """
    for decorator in node.decorator_list:
        target = (
            decorator.func if isinstance(decorator, ast.Call) else decorator
        )
        if not (isinstance(target, ast.Attribute) and target.attr == "command"):
            continue
        if isinstance(decorator, ast.Call):
            for keyword in decorator.keywords:
                if keyword.arg == "name" and isinstance(
                    keyword.value, ast.Constant
                ):
                    return str(keyword.value.value)
        return node.name.replace("_", "-")
    return None


def _accepted_options(module_name: str, subcommand: str | None) -> set[str]:
    """Long option names the target command accepts, as `--kebab-case`.

    Read straight from the source with `ast`, never by importing: four of
    these modules need `cv2`, which is only present with the `scripts` extra,
    and an import-based check skipped exactly the specs it should be guarding.
    Running `--help` per spec would be slower and no more truthful.
    """
    if subcommand is None:
        pytest.skip(f"{module_name} is invoked without a subcommand")

    spec = importlib.util.find_spec(module_name)
    assert spec and spec.origin, f"cannot locate {module_name} on disk"
    tree = ast.parse(open(spec.origin).read())

    commands = {
        name: node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and (name := _command_name(node)) is not None
    }
    assert subcommand in commands, (
        f"{module_name} has no `{subcommand}` command; it defines "
        f"{sorted(commands)}"
    )

    function = commands[subcommand]
    arguments = function.args
    parameters = [
        *arguments.posonlyargs,
        *arguments.args,
        *arguments.kwonlyargs,
    ]

    accepted = set()
    for parameter in parameters:
        accepted.add("--" + parameter.arg.replace("_", "-"))
        # An explicit `typer.Option("--flag")` in the annotation overrides the
        # name derived from the parameter, so collect those literals too.
        if parameter.annotation is not None:
            accepted.update(
                node.value
                for node in ast.walk(parameter.annotation)
                if isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and node.value.startswith("--")
            )
    return accepted


SPECS_WITH_FLAGS = [s for s in DATASET_SPECS if _flags(s)]


class TestDatasetSpecCliContract:
    @pytest.mark.parametrize("spec", SPECS_WITH_FLAGS, ids=lambda s: s.name)
    def test_every_flag_is_accepted_by_its_command(self, spec):
        module, subcommand = _module_and_subcommand(spec)
        accepted = _accepted_options(module, subcommand)

        unknown = [f for f in _flags(spec) if f not in accepted]
        assert not unknown, (
            f"{spec.name} passes {unknown} to `{module} {subcommand}`, which "
            f"accepts {sorted(accepted)}. The download exits non-zero and the "
            "cohort's directory is never created."
        )
