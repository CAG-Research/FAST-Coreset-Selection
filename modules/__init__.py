"""
FAST.fsm: frequency spectrum matching / distillation modules.

This package is extracted from `FAST/frequency_spectrum_metching.py` to make the
codebase easier to maintain and reuse.
"""

from .pipeline import run
from .per_class import run_per_class_selection, umap_select_indices_perclass
from .umap_spectral import UMAPSpectral, GraphConstructor, RFFBank, RFFMix
from .minmax_distiller import MinMaxDistiller
from .frequency_selector import DiscriminativeFrequencySelector

__all__ = [
    "run",
    "run_per_class_selection",
    "umap_select_indices_perclass",
    "UMAPSpectral",
    "GraphConstructor",
    "RFFBank",
    "RFFMix",
    "MinMaxDistiller",
    "DiscriminativeFrequencySelector",
]

