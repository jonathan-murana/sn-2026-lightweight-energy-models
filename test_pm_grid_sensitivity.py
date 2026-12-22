import importlib.util
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

import pm_grid_sensitivity as sensitivity


ROOT = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    'reference_experiments',
    ROOT / 'metrics_piecewise_sn_2026_(extension_of_cities2025).py',
)
reference = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(reference)


class PMGridSensitivityTests(unittest.TestCase):
    def test_split_is_seventy_thirty_and_test_targets_cannot_fit_models(self):
        data = sensitivity.load_trace('CN')
        original = sensitivity.prepare_node(data)
        self.assertEqual(len(original['training']), 4200)
        self.assertEqual(len(original['test']), 1800)
        self.assertTrue(original['training'].index.intersection(original['test'].index).empty)
        self.assertEqual(
            set(original['training'].index) | set(original['test'].index),
            set(data.index),
        )
        changed_data = data.copy()
        changed_data.loc[original['test'].index, 'TotalEnergy'] += 1000000
        changed = sensitivity.prepare_node(changed_data)
        pd.testing.assert_frame_equal(original['membership'], changed['membership'])
        pd.testing.assert_frame_equal(original['training'], changed['training'])
        np.testing.assert_array_equal(
            original['fitted']['projection'].coef_,
            changed['fitted']['projection'].coef_,
        )
        for key in ('feature_scaler', 'energy_scaler'):
            self.assertEqual(original['fitted'][key].n_samples_seen_, 4200)
            np.testing.assert_array_equal(
                original['fitted'][key].data_min_, changed['fitted'][key].data_min_
            )
            np.testing.assert_array_equal(
                original['fitted'][key].data_max_, changed['fitted'][key].data_max_
            )
        first_grid = sensitivity.evaluate_pm_grid(original, 4)
        changed_grid = sensitivity.evaluate_pm_grid(changed, 4)
        for zone, model in first_grid['models'].items():
            np.testing.assert_array_equal(
                model.coef_, changed_grid['models'][zone].coef_
            )
            self.assertEqual(
                model.intercept_, changed_grid['models'][zone].intercept_
            )
        for metric in sensitivity.METRIC_COLUMNS:
            self.assertNotAlmostEqual(first_grid[metric], changed_grid[metric])

    def test_four_by_four_matches_existing_pm_on_the_same_training_rows(self):
        for node in sensitivity.NODES:
            with self.subTest(node=node):
                data = sensitivity.load_trace(node)
                prepared = sensitivity.prepare_node(data)
                fitted, _ = reference.fit_training_piecewise(
                    data.loc[prepared['training'].index]
                )
                test = reference.transform_partition(
                    data.loc[prepared['test'].index], fitted
                )
                expected = []
                expected_residuals = []
                counts = []
                for zone, model in fitted['models'].items():
                    local = test[test['zone'] == zone]
                    prediction = model.predict(local[['L', 'cycles']])
                    residuals = prediction - local['real'].to_numpy()
                    expected_residuals.extend(residuals)
                    counts.append(len(local))
                    expected.append(
                        float(np.sqrt(np.mean(
                            residuals ** 2
                        )) * 100)
                    )
                evaluated = sensitivity.evaluate_pm_grid(prepared, 4)
                np.testing.assert_allclose(
                    evaluated['cells']['nrmse'], expected, rtol=0, atol=1e-10
                )
                self.assertAlmostEqual(
                    evaluated['global_NRMSE'],
                    100 * np.sqrt(np.mean(np.square(expected_residuals))), places=10
                )
                self.assertAlmostEqual(
                    evaluated['weighted_mean_NRMSE'], np.average(expected, weights=counts),
                    places=10,
                )

    def test_empty_cells_are_not_zero_errors_and_unsupported_test_cells_are_unavailable(self):
        prepared = {
            'training': pd.DataFrame(
                {'L': [0.1, 0.2, 0.8, 0.9], 'cycles': [0.1, 0.2, 0.8, 0.9],
                 'real': [0.1, 0.2, 0.8, 0.9]}
            ),
            'test': pd.DataFrame(
                {'L': [0.15, 0.85], 'cycles': [0.15, 0.85],
                 'real': [0.20, 0.95]}, index=[10, 11]
            ),
        }
        evaluated = sensitivity.evaluate_pm_grid(prepared, 2)
        self.assertAlmostEqual(evaluated['global_NRMSE'], np.sqrt(62.5), places=10)
        self.assertAlmostEqual(evaluated['weighted_mean_NRMSE'], 7.5, places=10)
        self.assertEqual(evaluated['coverage']['evaluated_cells'], 2)
        self.assertTrue(
            evaluated['cells'].loc[
                evaluated['cells']['status'] == 'no_test_samples', 'nrmse'
            ].isna().all()
        )
        missing_model = dict(prepared, test=pd.concat([
            prepared['test'],
            pd.DataFrame({'L': [0.15], 'cycles': [0.85], 'real': [0.5]}, index=[12]),
        ]))
        unsupported = sensitivity.evaluate_pm_grid(missing_model, 2)
        for metric in sensitivity.METRIC_COLUMNS:
            self.assertTrue(np.isnan(unsupported[metric]))
        self.assertEqual(unsupported['coverage']['unsupported_test_samples'], 1)
        singleton = dict(prepared, training=prepared['training'].drop(index=3))
        unsupported = sensitivity.evaluate_pm_grid(singleton, 2)
        for metric in sensitivity.METRIC_COLUMNS:
            self.assertTrue(np.isnan(unsupported[metric]))
        self.assertEqual(unsupported['coverage']['unsupported_test_cells'], 1)

    def test_cell_edges_and_out_of_range_values_follow_the_pm_convention(self):
        frame = pd.DataFrame({
            'L': [-0.1, 0.25, 0.5, 0.75, 1.1],
            'cycles': [-0.1, 0.25, 0.5, 0.75, 1.1],
        })
        original = frame.copy()
        np.testing.assert_array_equal(
            sensitivity.assign_cells(frame, 4), [0, 0, 5, 10, 15]
        )
        pd.testing.assert_frame_equal(original, frame)


if __name__ == '__main__':
    unittest.main()
