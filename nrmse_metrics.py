"""NRMSE summaries for residuals on a common normalized energy scale."""

import numpy as np


METRIC_COLUMNS = ('global_NRMSE', 'weighted_mean_NRMSE')
METRIC_LABELS = {
    'global_NRMSE': r'$\mathrm{NRMSE}_{\mathrm{global}}$',
    'weighted_mean_NRMSE': r'$\overline{\mathrm{NRMSE}}_{\mathrm{w}}$',
}
METRIC_DEFINITIONS = {
    'global_NRMSE': '100 * sqrt(mean of squared normalized residuals over all individual evaluation observations)',
    'weighted_mean_NRMSE': 'Mean of cell NRMSE values weighted by evaluation observation counts in each cell',
}


def summarize_nrmse(cell_residuals):
    """Compute the global error point by point and a sample-count-weighted mean."""
    cells = []
    for residuals in cell_residuals:
        residuals = np.asarray(residuals, dtype=float)
        if residuals.ndim != 1 or not np.isfinite(residuals).all():
            raise ValueError('Los residuos deben ser vectores finitos')
        if residuals.size:
            cells.append(residuals)
    if not cells:
        raise ValueError('Se necesita al menos una observacion de evaluacion')
    # Evaluate every observation directly; do not reconstruct the global metric
    # from cell RMSE values, rounded table entries, or training counts.
    residuals = np.concatenate(cells)
    global_error = float(100 * np.sqrt(np.mean(residuals ** 2)))
    counts = [cell.size for cell in cells]
    cell_errors = [100 * np.sqrt(np.mean(cell ** 2)) for cell in cells]
    weighted_mean = float(np.average(cell_errors, weights=counts))
    return dict(zip(METRIC_COLUMNS, (global_error, weighted_mean)))
