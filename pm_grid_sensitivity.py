# -*- coding: utf-8 -*-
"""Sensitivity of PM to grid size, using a fixed global 70/30 split.

Run with .venv/Scripts/python.exe pm_grid_sensitivity.py.
This separate experiment writes its own outputs under salida/.
"""

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from nrmse_metrics import METRIC_COLUMNS, METRIC_DEFINITIONS, METRIC_LABELS, summarize_nrmse


DATA_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = DATA_DIR / 'salida'
NODES = ('CN', 'ESB', 'DAM', 'SKN')
GRID_SIZES = tuple(range(2, 9))
RANDOM_STATE = 11
MIN_TRAINING_SAMPLES = 2
OUTPUT_STEM = 'sensibilidad_PM_grilla_70_30'


def load_trace(node):
    raw = pd.read_csv(DATA_DIR / f'{node}.txt', sep=' ')
    active = raw['Experiment'].ne('sleep')
    data = raw.loc[active, ['L3', 'L2', 'cycles']].copy()
    data['TotalEnergy'] = (
        raw.loc[active, 'Energy(PKG)[J]'] + raw.loc[active, 'Energy(DRAM)[J]']
    )
    return data


def projected_features(data, projection):
    return pd.DataFrame({
        'L': projection.coef_[0] * data['L3'] + projection.coef_[1] * data['L2'],
        'cycles': data['cycles'],
    }, index=data.index)


def prepare_node(data, random_state=RANDOM_STATE):
    """Fit preprocessing on the 70% training partition once for all grids."""
    if not data.index.is_unique or not np.isfinite(data.to_numpy()).all():
        raise ValueError('Los registros requieren indices unicos y datos finitos')
    training, testing = train_test_split(
        data, test_size=0.3, random_state=random_state
    )
    projection = LinearRegression().fit(
        training[['L3', 'L2']], training['TotalEnergy']
    )
    fitted = {
        'projection': projection,
        'feature_scaler': MinMaxScaler().fit(projected_features(training, projection)),
        'energy_scaler': MinMaxScaler().fit(training[['TotalEnergy']]),
    }
    if fitted['energy_scaler'].data_range_[0] <= 0:
        raise ValueError('El rango de energia de training debe ser positivo')
    prepared = {}
    membership = []
    for name, partition in (('training', training), ('test', testing)):
        normalized = pd.DataFrame(
            fitted['feature_scaler'].transform(projected_features(partition, projection)),
            columns=['L', 'cycles'], index=partition.index,
        )
        normalized['real'] = fitted['energy_scaler'].transform(
            partition[['TotalEnergy']]
        ).ravel()
        prepared[name] = normalized
        membership.append(pd.DataFrame({'partition': name}, index=partition.index))
    prepared['fitted'] = fitted
    prepared['membership'] = pd.concat(membership).sort_index()
    prepared['membership'].index.name = 'source_index'
    return prepared


def assign_cells(frame, grid_size):
    if not isinstance(grid_size, (int, np.integer)) or grid_size < 2:
        raise ValueError('La grilla debe tener al menos dos divisiones por eje')
    thresholds = np.arange(1, grid_size, dtype=float) / grid_size
    l_bins = np.searchsorted(thresholds, frame['L'], side='left')
    cycle_bins = np.searchsorted(thresholds, frame['cycles'], side='left')
    # Out-of-range test values use outer cells, without clipping their values.
    return pd.Series(
        grid_size * l_bins + cycle_bins, index=frame.index, name='cell'
    )


def evaluate_pm_grid(prepared, grid_size):
    """Fit only local PM regressions and evaluate each on its own test cell."""
    training = prepared['training']
    testing = prepared['test']
    training_cells = assign_cells(training, grid_size)
    test_cells = assign_cells(testing, grid_size)
    models = {}
    rows = []
    cell_residuals = []
    for cell in range(grid_size ** 2):
        local_training = training.loc[training_cells == cell]
        local_test = testing.loc[test_cells == cell]
        model = None
        if len(local_training) >= MIN_TRAINING_SAMPLES:
            model = LinearRegression().fit(
                local_training[['L', 'cycles']], local_training['real']
            )
            models[cell] = model
        error = np.nan
        if local_test.empty:
            status = 'no_test_samples'
        elif model is None:
            status = 'insufficient_training'
        else:
            predictions = model.predict(local_test[['L', 'cycles']])
            residuals = predictions - local_test['real'].to_numpy()
            cell_residuals.append(residuals)
            error = float(np.sqrt(np.mean(
                residuals ** 2
            )) * 100)
            status = 'ok'
        rows.append({
            'cell': cell,
            'L_bin': cell // grid_size,
            'cycles_bin': cell % grid_size,
            'training_count': len(local_training),
            'test_count': len(local_test),
            'nrmse': error,
            'status': status,
        })
    cells = pd.DataFrame(rows)
    valid = cells['status'].eq('ok')
    unsupported = cells['status'].eq('insufficient_training')
    metrics = (
        summarize_nrmse(cell_residuals)
        if valid.any() and not unsupported.any()
        else dict.fromkeys(METRIC_COLUMNS, np.nan)
    )
    coverage = {
        'total_cells': grid_size ** 2,
        'trained_cells': len(models),
        'occupied_test_cells': int(cells['test_count'].gt(0).sum()),
        'evaluated_cells': int(valid.sum()),
        'unsupported_test_cells': int(unsupported.sum()),
        'unsupported_test_samples': int(cells.loc[unsupported, 'test_count'].sum()),
        'available': bool(all(np.isfinite(value) for value in metrics.values())),
    }
    return {
        **metrics, 'cells': cells,
        'coverage': coverage, 'models': models,
    }


def sensitivity_table_latex(summary, coverage):
    nodes = [
        column.removesuffix('_global_NRMSE') for column in summary.columns
        if column.endswith('_global_NRMSE') and column != 'Mean_global_NRMSE'
    ]
    groups = nodes + ['Mean']
    coverage_lookup = {
        (row['node'], row['grid_size']): row
        for row in coverage.to_dict(orient='records')
    }
    lines = [
        '% Generated by pm_grid_sensitivity.py; only PM; fixed 70/30 split, seed 11.',
        '% Requires amsmath, booktabs, xcolor. Full precision is saved in CSV.',
        r'\begin{table}[!h]',
        r'\color{blue}',
        r'\centering',
        r'\setlength{\tabcolsep}{6pt}',
        r'\caption{Sensitivity of PM to grid size: global test NRMSE and observation-weighted mean cell NRMSE with a fixed 70/30 training/test split. Mean averages each metric across nodes with equal node weights.}',
        r'\label{tab:sensibilidad_PM_grilla_70_30}',
        r'\begin{tabular}{l' + 'r' * len(groups) + '}',
        r'\toprule',
        'Grid & ' + ' & '.join(groups) + r' \\',
    ]
    for metric in METRIC_COLUMNS:
        lines.extend([
            r'\midrule',
            rf'\multicolumn{{{len(groups) + 1}}}{{l}}{{{METRIC_LABELS[metric]}}} \\',
        ])
        for size, row in summary.iterrows():
            values = []
            for node in groups:
                error = row[f'{node}_{metric}']
                if not np.isfinite(error):
                    values.append('--')
                    continue
                affected_nodes = nodes if node == 'Mean' else [node]
                partial = any(
                    coverage_lookup[affected, size]['occupied_test_cells'] < size ** 2
                    for affected in affected_nodes
                )
                values.append(
                    '$' + f'{error:.3f}' + r'^{*}$' if partial else f'{error:.3f}'
                )
            lines.append('$' + rf'{size}\times{size}$ & ' + ' & '.join(values) + r' \\')
    lines.extend([
        r'\bottomrule',
        r'\end{tabular}',
        r'\par\smallskip',
        r'\begin{minipage}{0.95\linewidth}\footnotesize',
        r'Energy is normalized using the training energy range; both NRMSE summaries are multiplied by 100.',
        r'Global NRMSE is calculated directly over all test observations. The weighted mean uses test observation counts in each cell.',
        r'$^{*}$ Some cells have no test observations; all test observations still contribute to both metrics.',
        r'A dash indicates that at least one occupied test cell has fewer than two training samples; both metrics are unavailable for that node.',
        r'The cross-node mean is reported only when all node values are available.',
        r'\end{minipage}',
        r'\end{table}',
    ])
    return '\n'.join(lines)


def run_sensitivity(nodes=NODES, grid_sizes=GRID_SIZES, output_dir=OUTPUT_DIR,
                    random_state=RANDOM_STATE):
    nodes = tuple(nodes)
    grid_sizes = tuple(grid_sizes)
    summary = pd.DataFrame(
        index=pd.Index(grid_sizes, name='grid_size'),
        columns=[f'{node}_{metric}' for node in nodes for metric in METRIC_COLUMNS],
        dtype=float,
    )
    cell_frames = []
    coverage_rows = []
    membership_frames = []
    metadata = {
        'model': 'PM',
        'split': {'training': 0.7, 'test': 0.3},
        'random_state': random_state,
        'grid_sizes': list(grid_sizes),
        'same_split_and_preprocessing_for_all_grids': True,
        'preprocessing_fit_partition': 'training',
        'regression_fit_partition': 'training',
        'evaluation_partition': 'test',
        'minimum_training_samples_per_cell': MIN_TRAINING_SAMPLES,
        'metrics': METRIC_DEFINITIONS,
        'normalization': 'Training energy range; NRMSE values multiplied by 100',
        'weighting_counts_partition': 'test',
        'unsupported_test_cell_policy': 'Mark both node metrics unavailable; never drop test samples that lack a local model',
        'empty_test_cell_policy': 'Cells without test samples have zero weight; leave their undefined cell NRMSE empty',
        'cross_node_mean': 'Unweighted mean, available only when all requested nodes are available',
        'grid': 'Equally spaced bins in training-normalized L and cycles; cell = grid_size * L_bin + cycles_bin',
        'out_of_training_range': 'Assign to outer cell without clipping features or energy',
        'nodes': {},
    }
    for node in nodes:
        data = load_trace(node)
        prepared = prepare_node(data, random_state)
        membership = prepared['membership'].reset_index()
        membership.insert(0, 'node', node)
        membership_frames.append(membership)
        fitted = prepared['fitted']
        metadata['nodes'][node] = {
            'source': f'{node}.txt',
            'source_sha256': hashlib.sha256((DATA_DIR / f'{node}.txt').read_bytes()).hexdigest(),
            'counts': {name: len(prepared[name]) for name in ('training', 'test')},
            'projection_coefficients': fitted['projection'].coef_.tolist(),
            'feature_training_min': fitted['feature_scaler'].data_min_.tolist(),
            'feature_training_max': fitted['feature_scaler'].data_max_.tolist(),
            'energy_training_min_J': float(fitted['energy_scaler'].data_min_[0]),
            'energy_training_range_J': float(fitted['energy_scaler'].data_range_[0]),
        }
        for size in grid_sizes:
            evaluated = evaluate_pm_grid(prepared, size)
            for metric in METRIC_COLUMNS:
                summary.loc[size, f'{node}_{metric}'] = evaluated[metric]
            cells = evaluated['cells'].copy()
            cells.insert(0, 'grid_size', size)
            cells.insert(0, 'node', node)
            cell_frames.append(cells)
            coverage_rows.append(dict(node=node, grid_size=size, **evaluated['coverage']))
        print(f'{node}: training={len(prepared["training"])}, test={len(prepared["test"])}')
    for metric in METRIC_COLUMNS:
        columns = [f'{node}_{metric}' for node in nodes]
        summary[f'Mean_{metric}'] = summary[columns].mean(axis=1, skipna=False)
    coverage = pd.DataFrame(coverage_rows)
    latex = sensitivity_table_latex(summary, coverage)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_dir / f'{OUTPUT_STEM}.csv')
    pd.concat(cell_frames, ignore_index=True).to_csv(
        output_dir / f'{OUTPUT_STEM}_celdas.csv', index=False
    )
    coverage.to_csv(output_dir / f'{OUTPUT_STEM}_cobertura.csv', index=False)
    pd.concat(membership_frames, ignore_index=True).to_csv(
        output_dir / f'{OUTPUT_STEM}_splits.csv', index=False
    )
    (output_dir / f'{OUTPUT_STEM}_metadata.json').write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + '\n', encoding='utf-8'
    )
    table_path = output_dir / f'{OUTPUT_STEM}.tex'
    table_path.write_text(latex + '\n', encoding='utf-8')
    document = (
        '\\documentclass{article}\n'
        '\\usepackage[a4paper,landscape,margin=1.5cm]{geometry}\n'
        '\\usepackage{amsmath,booktabs,xcolor}\n'
        '\\begin{document}\n\n' + latex + '\n\n\\end{document}\n'
    )
    (output_dir / f'{OUTPUT_STEM}_documento.tex').write_text(document, encoding='utf-8')
    print(f'Tabla generada: {table_path}')
    return summary, coverage


if __name__ == '__main__':
    run_sensitivity()
