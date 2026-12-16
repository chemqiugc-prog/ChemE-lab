"""Built-in cross-domain plugin registry helper for ProAct Lab."""
from __future__ import annotations

from proact_lab_core import LabKernel

from .industrial_timeseries import PlantSoftSensorDataPlugin, TimeSeriesLagPrepPlugin
from .molecular_property import MolBoilingPointDataPlugin, MolFamilySplitPrepPlugin
from .tabular_shared import RegressionEvalPlugin, RidgeRegressorTrainPlugin, TabularAppPlugin


def mount_builtin_plugins(kernel: LabKernel) -> LabKernel:
    """Mount all Phase-1 built-in cross-domain plugins onto a LabKernel."""
    for plugin in (
        MolBoilingPointDataPlugin(),
        MolFamilySplitPrepPlugin(),
        PlantSoftSensorDataPlugin(),
        TimeSeriesLagPrepPlugin(),
        RidgeRegressorTrainPlugin(),
        RegressionEvalPlugin(),
        TabularAppPlugin(),
    ):
        kernel.mount(plugin)
    return kernel


__all__ = [
    "MolBoilingPointDataPlugin",
    "MolFamilySplitPrepPlugin",
    "PlantSoftSensorDataPlugin",
    "RegressionEvalPlugin",
    "RidgeRegressorTrainPlugin",
    "TabularAppPlugin",
    "TimeSeriesLagPrepPlugin",
    "mount_builtin_plugins",
]
