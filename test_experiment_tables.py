import contextlib
import importlib.util
import io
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
            self.assertEqual(results.shape, (10, 18))
            self.assertTrue(np.isfinite(results.iloc[:, 1:].to_numpy()).all())
            # Reference obtained by running the original code before the change.
            np.testing.assert_allclose(
                results['mean_RMSE'],
                [
                    4.704256795273549, 5.593165292603926, 7.14730043439163,
                    9.362088713243958, 7.460084256480765, 9.475665491436505,
                    19.312819214954676, 6.7703512495920295,
                    5.777492966742569, 9.23073680472941,
                ],
                rtol=0, atol=1e-10,
            )
            np.testing.assert_allclose(
                results['mean_RMSE'], results.iloc[:, 2:].mean(axis=1),
                rtol=0, atol=1e-12,
            )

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


class PMDifferenceTests(unittest.TestCase):
    def test_cell_differences_use_the_matching_pm_cell_and_mean_before_rounding(self):
        baseline = np.arange(16, dtype=float) + 10.004
        expected = np.array([1.002, -1.998, 0.002, 4.002] + [0.0] * 12)
        columns = [f'cell_{cell}' for cell in range(16)]
        table = pd.DataFrame(
            [baseline + expected, baseline], index=['E4', 'PM'], columns=columns
        )
        # Compute the mean from the cells rather than another input column.
        table.insert(0, 'mean_RMSE', [999.0, 0.0])
        differences = experiments.compute_pm_cell_differences(table)
        self.assertEqual(list(differences.columns), ['Mean'] + columns)
        np.testing.assert_array_equal(differences.loc['PM'], np.zeros(17))
        np.testing.assert_allclose(
            differences.loc['E4', columns], expected, rtol=0, atol=1e-12
        )
        self.assertAlmostEqual(differences.loc['E4', 'Mean'], 0.188, places=12)

    def test_signed_differences_align_models_and_average_before_rounding(self):
        tables = {
            'CN': pd.DataFrame(
                {'mean_RMSE': [10.004, 11.006, 9.003]},
                index=['PM', 'E4', 'BN'],
            ),
            'ESB': pd.DataFrame(
                {'mean_RMSE': [21.003, 20.004, 18.006]},
                index=['BN', 'PM', 'E4'],
            ),
            'DAM': pd.DataFrame(
                {'mean_RMSE': [30.006, 29.003, 30.004]},
                index=['E4', 'BN', 'PM'],
            ),
            'SKN': pd.DataFrame(
                {'mean_RMSE': [40.004, 40.003, 44.006]},
                index=['PM', 'BN', 'E4'],
            ),
        }
        differences = experiments.compute_pm_differences(tables)
        self.assertEqual(
            list(differences.columns), ['CN', 'ESB', 'DAM', 'SKN', 'Mean']
        )
        np.testing.assert_array_equal(differences.loc['PM'], np.zeros(5))
        np.testing.assert_allclose(
            differences.loc['E4'], [1.002, -1.998, 0.002, 4.002, 0.752],
            rtol=0, atol=1e-12,
        )
        np.testing.assert_allclose(
            differences.loc['BN'], [-1.001, 0.999, -1.001, -0.001, -0.251],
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
            self.result['selections'],
        )
        energy_min = fitted['energy_scaler'].data_min_[0]
        energy_range = fitted['energy_scaler'].data_range_[0]
        for row, (name, selection) in zip(rows, self.result['selections']):
            self.assertIn(name, names)
            expected_errors = []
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
                expected_errors.append(
                    100 * np.sqrt(np.mean(
                        (prediction_joules - validation['TotalEnergy'].to_numpy()) ** 2
                    )) / energy_range
                )
            np.testing.assert_allclose(
                row, [np.mean(expected_errors)] + expected_errors,
                rtol=0, atol=1e-10,
            )


if __name__ == '__main__':
    unittest.main()
