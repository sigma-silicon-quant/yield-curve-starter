"""Principal components of daily yield curve changes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ycurve.interpolation import Array


@dataclass(frozen=True)
class CurvePCA:
    """Loadings are unit vectors in columns, ordered by variance.

    ``variances`` are in bp squared, one per component, and sum to the total variance.
    """

    tenors: Array
    loadings: Array
    variances: Array

    @property
    def shares(self) -> Array:
        """Fraction of the total variance explained by each component."""
        raise NotImplementedError("Milestone M7: CurvePCA.shares")

    def scores(self, changes: pd.DataFrame) -> Array:
        """Factor moves: project (uncentred) changes on the loadings. One row per day."""
        raise NotImplementedError("Milestone M7: CurvePCA.scores")

    def one_sd_move(self, k: int) -> Array:
        """The curve move, in bp per tenor, for a one standard deviation move of factor ``k``."""
        raise NotImplementedError("Milestone M7: CurvePCA.one_sd_move")


def fit_pca(changes: pd.DataFrame) -> CurvePCA:
    r"""Eigen-decomposition of the sample covariance :math:`\Sigma = W \Lambda W^\top`.

    Use the covariance, not the correlation matrix: every column is already in basis points, and
    a hedge has to care about which tenors move more. An eigenvector's sign is arbitrary, so fix
    it: the longest tenor always loads positively.
    """
    raise NotImplementedError("Milestone M7: fit_pca")
