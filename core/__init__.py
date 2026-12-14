"""Core alert aggregation and management.

The package-level names below load on first use, not at import. Importing a
light submodule (``core.snr_etc``, ``core.funnel``) must not drag in
``alert_aggregator`` and the rest: those need pipeline-only packages
(scipy, matplotlib, ...) that prod does not install (Render installs only
requirements-api.txt), and an eager import here made every
``from core.<x> import ...`` fail on prod.
"""

import importlib

_LAZY = {
    'AlertAggregator': 'alert_aggregator',
    'PeakFitter': 'peak_fitting',
    'villar_flux': 'peak_fitting',
    'villar_peak_from_params': 'peak_fitting',
    'extract_villar_peaks': 'peak_fitting',
    'compute_merit': 'magellan_planning',
    'filter_observable_targets': 'magellan_planning',
    'write_magellan_catalog': 'magellan_planning',
    'optimize_observing_sequence': 'magellan_planning',
    'ReportGenerator': 'report',
}

__all__ = list(_LAZY)


def __getattr__(name):
    if name in _LAZY:
        module = importlib.import_module(f'.{_LAZY[name]}', __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
