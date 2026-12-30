"""Paper II pole inference. Import before NumPy to set BLAS thread limits."""

import os

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"

from .dense import dense_view
from .geometry import Ephemeris
from .inference import predict_axes
from .photometry import fink_rows, gaia_ccds
from .prepare import calibrate
from .search import search_periods

__all__ = ["Ephemeris", "calibrate", "dense_view", "fink_rows", "gaia_ccds",
           "predict_axes", "search_periods"]
