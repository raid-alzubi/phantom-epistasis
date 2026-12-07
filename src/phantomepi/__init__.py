"""phantomepi: benchmarking phantom epistasis and cis-exclusion safeguards.

Code for "Phantom epistasis in machine-learning interaction discovery: a benchmark of
cis-exclusion safeguards in the MHC" (Alzubi, submitted to BMC Bioinformatics).
"""
from . import epi_methods
from .api import ld_aware_scan

__version__ = "1.1.0"
__all__ = ["epi_methods", "ld_aware_scan", "__version__"]
