import contextlib
import importlib.util
import io
import json
from itertools import combinations
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
SCRIPT = ROOT / 'metrics_piecewise_sn_2026_(extension_of_cities2025).py'
SPEC = importlib.util.spec_from_file_location('experiment_tables', SCRIPT)
experiments = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(experiments)


class ExperimentTablesTests(unittest.TestCase):
    def test_cn_results_survive_adding_tables(self):
        cn = next(
            table for table in experiments.TABLE_EXPERIMENTS
            if table['label'] == 'tab:resumen_CN'
        )
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            output_dir = Path(directory)
            with contextlib.redirect_stdout(io.StringIO()):
                experiments.generate_tables([cn], output_dir)
            original_table = (output_dir / cn['filename']).read_bytes()
            results = pd.read_csv(output_dir / Path(cn['filename']).with_suffix('.csv'))
            self.assertEqual(results.shape, (10, 19))
            self.assertNotIn('mean_RMSE', results.columns)
            self.assertTrue(np.isfinite(results.iloc[:, 1:].to_numpy()).all())
            # Reference obtained by running the original code before the change.
            np.testing.assert_allclose(
                results[[f'cell_{cell}' for cell in range(16)]].mean(axis=1),
                [
                    4.704256795273549, 5.593165292603926, 7.14730043439163,
                    9.362088713243958, 7.460084256480765, 9.475665491436505,
                    19.312819214954676, 6.7703512495920295,
                    5.777492966742569, 9.23073680472941,
                ],
                rtol=0, atol=1e-10,
            )
            metadata = json.loads((output_dir / 'resumen_CN_metadata.json').read_text())
            np.testing.assert_allclose(
                results['weighted_mean_NRMSE'],
                np.average(results.iloc[:, 3:], weights=metadata['evaluation_counts'], axis=1),
                rtol=0, atol=1e-12,
            )
            self.assertTrue((results['global_NRMSE'] >= results['weighted_mean_NRMSE']).all())

            with contextlib.redirect_stdout(io.StringIO()):
                document_path = experiments.generate_tables(output_dir=output_dir)
            self.assertEqual(
                original_table, (output_dir / cn['filename']).read_bytes()
            )
            document = document_path.read_text(encoding='utf-8')
            self.assertEqual(
                document.count(r'\begin{table}'), len(experiments.TABLE_EXPERIMENTS)
            )
            self.assertEqual(
                document.count(r'\color{blue}'), len(experiments.TABLE_EXPERIMENTS)
            )
            comparison = pd.read_csv(output_dir / 'comparacion_BN_ponderado.csv')
            self.assertEqual(len(comparison), 32)
            self.assertTrue((
                comparison['weighted_selection_weighted_NRMSE']
                <= comparison['unweighted_selection_weighted_NRMSE'] + 1e-12
            ).all())
            comparison = pd.read_csv(output_dir / 'comparacion_E4_ponderado.csv')
            self.assertEqual(len(comparison), 128)
            self.assertTrue((
                comparison['weighted_selection_weighted_NRMSE']
                <= comparison['unweighted_selection_weighted_NRMSE'] + 1e-9
            ).all())
            for model, expected_rows in (('BN', 32), ('E4', 128)):
                comparison = pd.read_csv(output_dir / f'comparacion_{model}_global.csv')
                self.assertEqual(len(comparison), expected_rows)
                self.assertTrue(comparison['criterion'].eq('global_NRMSE').all())
                self.assertTrue((
                    comparison['global_NRMSE'] <= comparison['baseline_global_NRMSE'] + 1e-9
                ).all())
            submodels = json.loads((output_dir / 'submodelos_E4_por_nodo_metadata.json').read_text())
            self.assertEqual(submodels['criterion'], 'unweighted_mean_NRMSE')
            for table in experiments.TABLE_EXPERIMENTS:
                self.assertTrue((output_dir / table['filename']).is_file())
                self.assertEqual(
                    document.count(r'\label{' + table['label'] + '}'), 1
                )

    def test_duplicate_tables_cannot_overwrite_previous_results(self):
        cn = experiments.TABLE_EXPERIMENTS[0]
        duplicates = [
            dict(cn, label='tab:other'),
            dict(cn, filename='other.tex'),
        ]
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            output_dir = Path(directory)
            for duplicate in duplicates:
                with self.subTest(duplicate=duplicate):
                    with self.assertRaisesRegex(ValueError, 'unicos'):
                        experiments.generate_tables([cn, duplicate], output_dir)
            self.assertEqual(list(output_dir.iterdir()), [])


class CrossNodeSourceProjectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.traces = experiments.load_traces()

    def test_source_coefficients_are_reused_without_fitting_a_destination_model(self):
        source = self.traces['CN']
        target = self.traces['ESB']
        regression_class = experiments.LinearRegression
        expected_projection = regression_class().fit(
            source[['L3', 'L2']], source['TotalEnergy']
        )
        with mock.patch.object(
            experiments, 'LinearRegression', wraps=regression_class
        ) as constructor:
            _, transformed, projection = experiments.prepare_reference_nodes(source, target)
        self.assertEqual(constructor.call_count, 1)
        np.testing.assert_array_equal(projection.coef_, expected_projection.coef_)
        l_values = (
            expected_projection.coef_[0] * target['L3'].to_numpy()
            + expected_projection.coef_[1] * target['L2'].to_numpy()
        )
        expected_l = (l_values - l_values.min()) / (l_values.max() - l_values.min())
        np.testing.assert_allclose(transformed['L'], expected_l, rtol=0, atol=1e-12)
        with mock.patch.object(
            experiments, 'LinearRegression', wraps=regression_class
        ) as constructor:
            _, cached_transform, reused = experiments.prepare_reference_nodes(
                source, target, source_projection=projection
            )
        self.assertEqual(constructor.call_count, 0)
        self.assertIs(reused, projection)
        pd.testing.assert_frame_equal(transformed, cached_transform)

    def test_destination_energy_cannot_change_L_or_its_source_coefficients(self):
        source = self.traces['CN']
        target = self.traces['ESB']
        _, original, projection = experiments.prepare_reference_nodes(source, target)
        changed_target = target.copy()
        changed_target.loc[changed_target.index[::2], 'TotalEnergy'] += 1000000
        _, changed, changed_projection = experiments.prepare_reference_nodes(
            source, changed_target
        )
        np.testing.assert_array_equal(projection.coef_, changed_projection.coef_)
        features = ['L3', 'L2', 'cycles', 'L']
        pd.testing.assert_frame_equal(original[features], changed[features])
        self.assertFalse(np.allclose(original['real'], changed['real']))


class RegionObservationCountsTests(unittest.TestCase):
    def test_full_dataset_counts_keep_empty_regions_and_have_no_total_row(self):
        data = pd.DataFrame({
            'L3': [0.0, 0.0, 1.0, 1.0],
            'L2': [0.0, 0.0, 0.0, 0.0],
            'cycles': [0.0, 1.0, 0.0, 1.0],
            'TotalEnergy': [0.0, 0.0, 1.0, 1.0],
        })
        more = pd.concat([data, data.iloc[[0, 0]]], ignore_index=True)
        counts = experiments.count_region_observations(
            {'A': data, 'B': more}, ('A', 'B')
        )
        self.assertEqual(list(counts.index), list(range(16)))
        self.assertEqual(list(counts.columns), ['A', 'B'])
        expected = np.zeros((16, 2), dtype=int)
        expected[[0, 3, 12, 15], :] = 1
        expected[0, 1] = 3
        np.testing.assert_array_equal(counts.to_numpy(), expected)
        self.assertEqual(counts.sum().to_dict(), {'A': 4, 'B': 6})


class ModelTrainingObservationCountsTests(unittest.TestCase):
    def test_counts_full_unique_regions_and_aligns_models_and_region_labels(self):
        regions = pd.DataFrame(
            {'A': np.arange(1, 17), 'B': 2 * np.arange(1, 17)},
            index=pd.Index(range(16), name='Region'),
        ).iloc[::-1]
        selections = {
            'A': {
                'PM': list(range(16)),
                'Repeated': [1] * 16,
                'Overlapping': [0, 1, 1, 3] * 4,
            },
            'B': {
                'Overlapping': [0, 0, 2, 2] * 4,
                'Repeated': [4] * 16,
                'PM': list(range(16)),
            },
        }
        counts = experiments.count_model_training_observations(regions, selections)
        expected = pd.DataFrame(
            {'A': [136, 2, 7], 'B': [272, 10, 8]},
            index=pd.Index(['PM', 'Repeated', 'Overlapping'], name='Model'),
        )
        pd.testing.assert_frame_equal(counts, expected)

    def test_percentages_use_each_node_total_and_average_before_rounding(self):
        counts = pd.DataFrame(
            {'A': [3, 1], 'B': [7, 2]},
            index=pd.Index(['PM', 'Subset'], name='Model'),
        )
        # Different node totals distinguish the mean percentage from a pooled ratio.
        totals = pd.Series({'B': 7, 'A': 3})
        summary = experiments.summarize_model_training_observations(counts, totals)
        pd.testing.assert_frame_equal(summary[['A', 'B']], counts)
        np.testing.assert_allclose(
            summary.loc['Subset', ['A_percent', 'B_percent']],
            [100 / 3, 200 / 7], rtol=0, atol=1e-12,
        )
        self.assertEqual(summary.loc['Subset', 'mean_observations'], 1.5)
        self.assertAlmostEqual(summary.loc['Subset', 'mean_percent'], 650 / 21, places=12)
        self.assertEqual(summary.loc['PM', 'mean_observations'], 5)
        self.assertEqual(summary.loc['PM', 'mean_percent'], 100)

    def test_caption_examples_sum_actual_unique_cells_for_each_node(self):
        regions = pd.DataFrame({
            'CN': [10, 20, 30, 40],
            'DAM': [50, 60, 70, 80],
        })
        ncl1 = r'$\text{NCL}_1$'
        selections = {
            'CN': {'BN': [1, 1, 3, 3]},
            'DAM': {ncl1: [0, 2, 0, 2]},
        }
        caption = experiments.model_training_observations_caption(
            'Counts.', regions, selections, (('BN', 'CN'), (ncl1, 'DAM'))
        )
        self.assertIn(
            r'BN on CN uses cells $1,3$: $20+40=60$ observations (60.00\% of 100)',
            caption,
        )
        self.assertIn(
            ncl1 + r' on DAM uses cells $0,2$: $50+70=120$ observations (46.15\% of 260)',
            caption,
        )


class BNWeightedSelectionTests(unittest.TestCase):
    """Retain checks for the historical baseline used in comparison reports."""
    def test_unequal_populations_change_a_block_choice(self):
        matrix = np.full((4, 4), 100.0)
        matrix[0, :2] = [1.0, 9.0]
        matrix[1, :2] = [5.0, 1.0]
        matrix[2, 2:] = [1.0, 5.0]
        matrix[3, 2:] = [4.0, 1.0]
        self.assertEqual(experiments.heuristic(matrix, [1, 1, 1, 1]), [1, 1, 3, 3])
        self.assertEqual(experiments.heuristic(matrix, [90, 10, 1, 1]), [0, 0, 3, 3])
        frame = pd.DataFrame(matrix)
        counts = [90, 10, 1, 1]
        residuals = {
            (row, col): np.full(counts[col], matrix[row, col] / 100)
            for row in range(4) for col in range(4)
        }
        selection = experiments.heuristic(matrix, np.ones(4))
        audit = experiments.bn_selection_audit(frame, counts, 'test', residuals, selection)
        self.assertEqual([group['changed'] for group in audit['groups']], [True, False])
        self.assertAlmostEqual(audit['groups'][0]['weighted_selection_weighted_NRMSE'], 1.8)
        self.assertAlmostEqual(audit['groups'][0]['unweighted_selection_weighted_NRMSE'], 4.6)

    def test_bn_minimizes_the_weighted_mean_rather_than_global_nrmse(self):
        matrix = np.full((4, 4), 50.0)
        matrix[0, :2] = [0.0, 10.0]
        matrix[1, :2] = [4.0, 4.0]
        matrix[2, 2:] = 0.0
        matrix[3, 2:] = 1.0
        # Weighted means: 2.5 versus 4; global errors: 5 versus 4.
        self.assertEqual(experiments.heuristic(matrix, [3, 1, 1, 1]), [0, 0, 2, 2])

    def test_invalid_counts_cannot_silently_revert_to_equal_weights(self):
        for counts in ([1], [1, -1, 1, 1], [np.nan, 1, 1, 1], [0, 0, 1, 1]):
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                experiments.heuristic(np.ones((4, 4)), counts)


class E4WeightedSelectionTests(unittest.TestCase):
    """Historical weighted-mean solver mode remains available for comparisons."""
    def test_unequal_populations_change_the_selected_regression(self):
        matrix = np.array([[1.0, 9.0], [5.0, 1.0]])
        self.assertEqual(experiments.solver(matrix, 1, False), [1, 1])
        self.assertEqual(experiments.solver(matrix, 1, False, [90, 10]), [0, 0])

    def test_e4_minimizes_weighted_mean_rather_than_global_nrmse(self):
        # Weighted means: 2.5 versus 4; global errors: 5 versus 4.
        matrix = np.array([[0.0, 10.0], [4.0, 4.0]])
        self.assertEqual(experiments.solver(matrix, 1, False, [3, 1]), [0, 0])

    def test_weighted_solution_matches_exhaustive_search_with_a_row_budget(self):
        matrix = np.array([
            [0.0, 8.0, 7.0, 6.0], [8.0, 0.0, 6.0, 7.0],
            [7.0, 6.0, 0.0, 5.0], [6.0, 7.0, 5.0, 0.0],
        ])
        counts = np.array([50, 30, 15, 5])
        selection = experiments.solver(matrix, 2, False, counts)
        self.assertLessEqual(len(set(selection)), 2)
        expected = min(
            np.average(matrix[list(rows), :].min(axis=0), weights=counts)
            for size in (1, 2) for rows in combinations(range(4), size)
        )
        actual = np.average(matrix[selection, np.arange(4)], weights=counts)
        self.assertAlmostEqual(actual, expected, places=12)

    def test_invalid_selection_counts_are_rejected(self):
        for counts in ([1], [1, -1], [np.nan, 1], [0, 0]):
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                experiments.solver(np.ones((2, 2)), 1, False, counts)


class GlobalNRMSESelectionTests(unittest.TestCase):
    def test_costs_use_individual_residuals_rather_than_cell_error_values(self):
        # Deliberately unrelated matrix values detect reconstruction from NRMSE.
        matrix = pd.DataFrame(np.full((2, 2), 999.0))
        residuals = {
            (0, 0): np.zeros(3), (0, 1): np.array([0.10]),
            (1, 0): np.full(3, 0.04), (1, 1): np.array([0.04]),
        }
        costs = experiments.selection_squared_error_matrix(matrix, residuals)
        np.testing.assert_allclose(costs, [[0, 0.01], [0.0048, 0.0016]], atol=1e-15)
        self.assertEqual(experiments.solver(costs, 1, False), [1, 1])
        # Weighted means choose row 0 (2.5 < 4); global errors choose row 1 (4 < 5).
        self.assertEqual(
            experiments.solver([[0, 10], [4, 4]], 1, False, [3, 1]), [0, 0]
        )

    def test_bn_global_choice_differs_from_weighted_mean(self):
        matrix = pd.DataFrame(np.full((4, 4), 50.0))
        matrix.iloc[0, :2] = [0, 10]
        matrix.iloc[1, :2] = [4, 4]
        matrix.iloc[2, 2:] = 1
        matrix.iloc[3, 2:] = 2
        counts = [3, 1, 2, 1]
        residuals = {
            (row, col): np.full(counts[col], matrix.iloc[row, col] / 100)
            for row in range(4) for col in range(4)
        }
        costs = experiments.selection_squared_error_matrix(matrix, residuals)
        self.assertEqual(experiments.global_bn_selection(costs), [1, 1, 2, 2])
        self.assertEqual(experiments.heuristic(matrix.to_numpy(), counts), [0, 0, 2, 2])

    def test_global_e4_matches_exhaustive_search_over_point_errors(self):
        matrix = pd.DataFrame([
            [0.0, 8.0, 7.0, 6.0], [8.0, 0.0, 6.0, 7.0],
            [7.0, 6.0, 0.0, 5.0], [6.0, 7.0, 5.0, 0.0],
        ])
        counts = [5, 3, 2, 1]
        residuals = {
            (row, col): np.linspace(0.5, 1.5, counts[col]) * matrix.iloc[row, col] / 100
            for row in range(4) for col in range(4)
        }
        costs = experiments.selection_squared_error_matrix(matrix, residuals)
        selection = experiments.solver(costs, 2, False)
        self.assertLessEqual(len(set(selection)), 2)
        expected = min(
            sum(min(np.sum(residuals[row, col] ** 2) for row in rows) for col in range(4))
            for size in (1, 2) for rows in combinations(range(4), size)
        )
        actual = np.concatenate([residuals[row, col] for col, row in enumerate(selection)])
        self.assertAlmostEqual(np.sum(actual ** 2), expected, places=12)

    def test_invalid_or_inconsistent_observation_errors_are_rejected(self):
        matrix = pd.DataFrame(np.zeros((2, 2)))
        baseline = {(row, col): np.zeros(2) for row in range(2) for col in range(2)}
        for invalid in (np.array([np.nan]), np.array([]), np.zeros(3)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                experiments.selection_squared_error_matrix(
                    matrix, baseline | {(1, 0): invalid}
                )


class PMDifferenceTests(unittest.TestCase):
    def test_cell_differences_use_the_matching_pm_cell_and_both_summary_metrics(self):
        baseline = np.arange(16, dtype=float) + 10.004
        expected = np.array([1.002, -1.998, 0.002, 4.002] + [0.0] * 12)
        columns = [f'cell_{cell}' for cell in range(16)]
        table = pd.DataFrame(
            [baseline + expected, baseline], index=['E4', 'PM'], columns=columns
        )
        table.insert(0, 'weighted_mean_NRMSE', [10.006, 12.004])
        table.insert(0, 'global_NRMSE', [15.006, 14.004])
        differences = experiments.compute_pm_cell_differences(table)
        self.assertEqual(list(differences.columns), list(experiments.METRIC_COLUMNS) + columns)
        np.testing.assert_array_equal(differences.loc['PM'], np.zeros(18))
        np.testing.assert_allclose(
            differences.loc['E4', columns], expected, rtol=0, atol=1e-12
        )
        self.assertAlmostEqual(differences.loc['E4', 'global_NRMSE'], 1.002, places=12)
        self.assertAlmostEqual(differences.loc['E4', 'weighted_mean_NRMSE'], -1.998, places=12)

    def test_signed_differences_align_models_and_average_before_rounding(self):
        tables = {
            'CN': pd.DataFrame(
                {'global_NRMSE': [10.004, 11.006, 9.003]},
                index=['PM', 'E4', 'BN'],
            ),
            'ESB': pd.DataFrame(
                {'global_NRMSE': [21.003, 20.004, 18.006]},
                index=['BN', 'PM', 'E4'],
            ),
            'DAM': pd.DataFrame(
                {'global_NRMSE': [30.006, 29.003, 30.004]},
                index=['E4', 'BN', 'PM'],
            ),
            'SKN': pd.DataFrame(
                {'global_NRMSE': [40.004, 40.003, 44.006]},
                index=['PM', 'BN', 'E4'],
            ),
        }
        for table in tables.values():
            table['weighted_mean_NRMSE'] = table['global_NRMSE'] / 2
        differences = experiments.compute_pm_differences(tables)
        self.assertEqual(
            list(differences.columns), [
                f'{node}_{metric}' for node in ('CN', 'ESB', 'DAM', 'SKN', 'Mean')
                for metric in experiments.METRIC_COLUMNS
            ]
        )
        np.testing.assert_array_equal(differences.loc['PM'], np.zeros(10))
        for model, expected in (
            ('E4', [1.002, -1.998, 0.002, 4.002, 0.752]),
            ('BN', [-1.001, 0.999, -1.001, -0.001, -0.251]),
        ):
            np.testing.assert_allclose(
                differences.loc[model],
                [value for error in expected for value in (error, error / 2)],
                rtol=0, atol=1e-12,
            )


class ValidationProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = experiments.load_traces()['CN']
        cls.result = experiments.build_validation_experiment(cls.data)

    def test_exact_disjoint_reproducible_split(self):
        membership = self.result['membership']
        self.assertEqual(
            membership['partition'].value_counts().to_dict(),
            {'training': 3600, 'test': 1200, 'validation': 1200},
        )
        self.assertTrue(membership.index.is_unique)
        self.assertEqual(set(membership.index), set(self.data.index))
        repeated = experiments.split_training_test_validation(self.data)
        for name, partition in repeated.items():
            self.assertEqual(
                set(partition.index),
                set(membership.index[membership['partition'] == name]),
            )
            self.assertEqual(
                set(membership.loc[partition.index, 'zone']), set(range(16))
            )
        self.assertEqual(
            self.result['fitted']['feature_scaler'].n_samples_seen_, 3600
        )
        self.assertEqual(
            self.result['fitted']['energy_scaler'].n_samples_seen_, 3600
        )

    def test_bn_uses_equal_cell_weights_on_test_before_validation(self):
        metadata = self.result['metadata']
        audit = metadata['BN_selection']
        self.assertEqual(audit['counts_partition'], 'test')
        self.assertEqual(audit['cell_counts'], metadata['zone_counts']['test'])
        self.assertEqual(audit['criterion'], 'unweighted_mean_NRMSE')
        self.assertEqual(audit['unweighted_selected_rows'], dict(self.result['selections'])['BN'])
        matrix = self.result['selection_matrix']
        for group in audit['groups']:
            cells = group['evaluation_cells']
            scores = matrix.loc[cells, cells].mean(axis=1)
            self.assertEqual(group['unweighted_training_cell'], scores.idxmin())

    def test_e4_minimizes_unweighted_test_cell_error_with_the_four_cell_limit(self):
        metadata = self.result['metadata']
        audit = metadata['E4_selection']
        self.assertEqual(audit['counts_partition'], 'test')
        self.assertEqual(audit['cell_counts'], metadata['zone_counts']['test'])
        self.assertEqual(
            audit['unweighted_selected_rows'], dict(self.result['selections'])[r'$\text{E}_4$']
        )
        self.assertEqual(audit['criterion'], 'unweighted_mean_NRMSE')
        self.assertLessEqual(len(audit['unweighted_training_cells']), 4)
        matrix = self.result['selection_matrix'].to_numpy()
        expected = min(
            matrix[list(rows), :].min(axis=0).mean()
            for size in range(1, 5) for rows in combinations(range(16), size)
        )
        actual = matrix[audit['unweighted_selected_rows'], np.arange(16)].mean()
        self.assertAlmostEqual(actual, expected, places=9)
        # Alternative global choices in the comparison report retain their meaning.
        errors = np.concatenate([
            self.result['selection_residuals'][row, col]
            for col, row in enumerate(audit['global_selected_rows'])
        ])
        self.assertAlmostEqual(
            audit['global_selection_global_NRMSE'], 100 * np.sqrt(np.mean(errors ** 2)),
            places=12,
        )

    def test_holdout_targets_cannot_fit_models_or_leak_validation_into_selection(self):
        fitted = self.result['fitted']
        membership = self.result['membership']
        for partition in ('test', 'validation'):
            with self.subTest(partition=partition):
                changed_data = self.data.copy()
                held_out = membership.index[membership['partition'] == partition]
                changed_data.loc[held_out, 'TotalEnergy'] += 1000000
                changed = experiments.build_validation_experiment(changed_data)
                np.testing.assert_array_equal(
                    fitted['projection'].coef_, changed['fitted']['projection'].coef_
                )
                for key in ('feature_scaler', 'energy_scaler'):
                    np.testing.assert_array_equal(
                        fitted[key].data_min_, changed['fitted'][key].data_min_
                    )
                    np.testing.assert_array_equal(
                        fitted[key].data_max_, changed['fitted'][key].data_max_
                    )
                for zone, model in fitted['models'].items():
                    np.testing.assert_array_equal(
                        model.coef_, changed['fitted']['models'][zone].coef_
                    )
                    self.assertEqual(
                        model.intercept_, changed['fitted']['models'][zone].intercept_
                    )
                if partition == 'validation':
                    pd.testing.assert_frame_equal(
                        self.result['selection_matrix'], changed['selection_matrix']
                    )
                    self.assertEqual(
                        self.result['selections'], changed['selections']
                    )
                    self.assertFalse(np.allclose(
                        self.result['validation_matrix'], changed['validation_matrix']
                    ))

    def test_reported_cell_errors_match_validation_predictions_in_joules(self):
        fitted = self.result['fitted']
        membership = self.result['membership']
        rows, names = experiments.evaluate_models(
            self.result['selection_matrix'], self.result['validation_matrix'],
            self.result['validation_residuals'], self.result['selections'],
        )
        energy_min = fitted['energy_scaler'].data_min_[0]
        energy_range = fitted['energy_scaler'].data_range_[0]
        for row, (name, selection) in zip(rows, self.result['selections']):
            self.assertIn(name, names)
            expected_errors = []
            expected_residuals = []
            counts = []
            for zone, selected_model in enumerate(selection):
                row_ids = membership.index[
                    (membership['partition'] == 'validation')
                    & (membership['zone'] == zone)
                ]
                validation = self.data.loc[row_ids]
                # Compute independently in joules without using the error matrix.
                l_values = (
                    fitted['projection'].coef_[0] * validation['L3'].to_numpy()
                    + fitted['projection'].coef_[1] * validation['L2'].to_numpy()
                )
                raw_features = np.column_stack(
                    [l_values, validation['cycles'].to_numpy()]
                )
                normalized = (
                    raw_features * fitted['feature_scaler'].scale_
                    + fitted['feature_scaler'].min_
                )
                model = fitted['models'][selected_model]
                prediction_joules = (
                    (normalized @ model.coef_ + model.intercept_) * energy_range
                    + energy_min
                )
                residuals = prediction_joules - validation['TotalEnergy'].to_numpy()
                expected_residuals.extend(residuals)
                counts.append(len(validation))
                expected_errors.append(
                    100 * np.sqrt(np.mean(
                        residuals ** 2
                    )) / energy_range
                )
            global_error = 100 * np.sqrt(np.mean(np.square(expected_residuals))) / energy_range
            weighted_mean = np.average(expected_errors, weights=counts)
            np.testing.assert_allclose(
                row, [global_error, weighted_mean] + expected_errors,
                rtol=0, atol=1e-10,
            )


if __name__ == '__main__':
    unittest.main()
