"""Method-resolution guards for every concrete task in `sepia/tasks/`.

Task behaviour is assembled from a base class and a handful of mixins.
Mixin composition has a specific
failure mode that is *silent*: get the base order wrong -- write
``class WSIClassificationTask(BaseTask, ClassificationHeadMixin)``
instead of ``(ClassificationHeadMixin, BaseTask)`` -- and Python happily
linearizes it, but `get_final_transform` then resolves to `BaseTask`'s
``return None`` instead of the label-encoding one. Nothing raises. The
run simply trains on unencoded labels.

The functional guards check the two silent failures by
behaviour rather than by name: label encoding really is installed for
classification tasks, and the feature-backed tasks really do suppress
the model's image transform.
"""

import importlib
import inspect
import pkgutil

import pytest
import torch

import sepia.tasks as tasks_pkg
from sepia.datasets.statistics import LabelStats
from sepia.tasks.base import BaseTask
from sepia.transforms.label import LabelEncoderTransform

# ------------------------------------------------------------------------------
# Discovery.
# ------------------------------------------------------------------------------

# `sepia.tasks.mixins` holds the composable partial implementations, not
# tasks. They all subclass `BaseTask` (that is what makes a bad base
# order a hard `TypeError` -- see the module docstring there), so they
# would otherwise show up as tasks here.
MIXIN_MODULE = "sepia.tasks.mixins"


def _discover_task_classes() -> dict[str, type[BaseTask]]:
    """
    Find every concrete `BaseTask` subclass defined under `sepia.tasks`.
    """
    found: dict[str, type[BaseTask]] = {}
    for module_info in pkgutil.iter_modules(tasks_pkg.__path__):
        module = importlib.import_module(f"sepia.tasks.{module_info.name}")
        for obj in vars(module).values():
            if not inspect.isclass(obj) or not issubclass(obj, BaseTask):
                continue
            if obj is BaseTask or not obj.__module__.startswith("sepia.tasks"):
                continue
            if obj.__module__ == MIXIN_MODULE or inspect.isabstract(obj):
                continue
            found[obj.__name__] = obj
    return found


TASK_CLASSES = _discover_task_classes()


def _provider(cls: type, name: str) -> str | None:
    """
    Name of the class in `cls.__mro__` that actually provides `name`.

    This is the resolution Python will perform at call time, computed
    the same way -- first class in MRO order whose own `__dict__` holds
    the attribute -- so it reports the *effective* owner, not the
    nominally intended one.
    """
    for klass in cls.__mro__:
        if name in vars(klass):
            return klass.__name__
    return None


# ------------------------------------------------------------------------------
# Functional guards: the two silent failures, checked by behaviour.
# ------------------------------------------------------------------------------

_CLASSIFICATION_HEAD_CFG = {
    "in_features": 8,
    "hidden_features": 8,
    "dropout": 0.0,
}


def _classification_tasks():
    from sepia.tasks.tile_classification import TileClassificationTask
    from sepia.tasks.wsi_classification import WSIClassificationTask

    return {
        "TileClassificationTask": TileClassificationTask(
            head_config=dict(_CLASSIFICATION_HEAD_CFG), device="cpu"
        ),
        "WSIClassificationTask": WSIClassificationTask(
            max_tiles=4,
            head_config=dict(_CLASSIFICATION_HEAD_CFG),
            device="cpu",
        ),
    }


@pytest.mark.parametrize(
    "task_name", ["TileClassificationTask", "WSIClassificationTask"]
)
def test_label_encoding_survives_method_resolution(task_name):
    """
    The exact silent failure a bad method resolution causes.

    If `get_final_transform` resolved to `BaseTask`'s ``return None``,
    or to a version that dropped the label processor, string labels
    would reach the loss unencoded and nothing would raise. So assert
    the resolved transform actually encodes.
    """
    task = _classification_tasks()[task_name]
    task.setup(
        LabelStats(
            nb_classes=3,
            class_counts=torch.ones(3),
            class_weights=torch.ones(3),
            label_to_idx={"benign": 0, "atypical": 1, "malignant": 2},
            idx_to_label=["benign", "atypical", "malignant"],
        )
    )

    final = task.get_final_transform()
    assert final is not None
    assert isinstance(final.label_processor, LabelEncoderTransform)
    # And it round-trips: the mapping installed is the one from stats.
    assert final.process_label("atypical") == 1
    assert final.process_label("malignant") == 2


@pytest.mark.parametrize(
    "task_name", ["TileClassificationTask", "WSIClassificationTask"]
)
def test_final_transform_requires_setup(task_name):
    # The pre-setup guard must hold whichever class provides the method:
    # without it, an un-setup task returns a transform with no encoder
    # and the labels go through raw.
    task = _classification_tasks()[task_name]
    with pytest.raises(RuntimeError, match="must be setup"):
        task.get_final_transform()


# Tasks that consume pre-extracted features. `apply_model_transform`
# must be False for all of them: the features are already encoded, so
# running the backbone's image normalization over them is an error, and
# `BaseTask`'s default is the permissive True.
_FEATURE_BACKED_TASKS = (
    "TileClassificationTask",
    "WSIClassificationTask",
    "TileRegressionTask",
    "WSIRegressionTask",
    "SurvivalTask",
)


@pytest.mark.parametrize("task_name", _FEATURE_BACKED_TASKS)
def test_feature_backed_tasks_suppress_the_model_transform(task_name):
    cls = TASK_CLASSES[task_name]
    kwargs: dict = {"head_config": dict(_CLASSIFICATION_HEAD_CFG)}
    if task_name in (
        "WSIClassificationTask",
        "WSIRegressionTask",
        "SurvivalTask",
    ):
        kwargs["max_tiles"] = 4
    task = cls(**kwargs)  # type: ignore[call-arg]

    assert task.apply_model_transform is False
    assert _provider(cls, "apply_model_transform") != "BaseTask"


def test_regression_tasks_share_one_activation_implementation():
    """
    `_activate` is applied in `compute_loss` *and* `postprocess`.

    If the two regression tasks ever resolved it to different classes,
    one could be trained in a bounded space and evaluated in an
    unbounded one -- a difference no metric would flag. Pin that they
    resolve to the same owner and agree numerically.
    """
    from sepia.tasks.tile_regression import TileRegressionTask
    from sepia.tasks.wsi_regression import WSIRegressionTask

    tile_owner = _provider(TileRegressionTask, "_activate")
    wsi_owner = _provider(WSIRegressionTask, "_activate")
    assert tile_owner == wsi_owner == "RegressionHeadMixin"

    logits = torch.tensor([[-2.0], [0.0], [3.5]])
    for activation in (None, "softplus", "relu"):
        tile = TileRegressionTask(
            head_config=dict(_CLASSIFICATION_HEAD_CFG),
            output_activation=activation,
        )
        wsi = WSIRegressionTask(
            max_tiles=4,
            head_config=dict(_CLASSIFICATION_HEAD_CFG),
            output_activation=activation,
        )
        torch.testing.assert_close(
            tile._activate(logits), wsi._activate(logits)
        )

    for task_cls in (TileRegressionTask, WSIRegressionTask):
        task = task_cls(  # type: ignore[call-arg]
            **(
                {"head_config": dict(_CLASSIFICATION_HEAD_CFG)}
                | ({"max_tiles": 4} if task_cls is WSIRegressionTask else {})
            ),
            output_activation="not-an-activation",
        )
        with pytest.raises(ValueError, match="Unknown output_activation"):
            task._activate(logits)
