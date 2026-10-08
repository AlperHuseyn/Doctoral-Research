"""experiment correctness only: synthetic fixtures, no real training/evaluation."""
import copy, json, tempfile, unittest
from dataclasses import FrozenInstanceError, replace, dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from autonomous_scenarios.training.data import PROTOCOL_SHA, INPUT_FEATURES, sha
from autonomous_scenarios.training.scaling import fit_fold_scalers, derive_targets, normalize_inputs, normalize_goals, normalize_increments
from autonomous_scenarios.training.trajectory_model import TrainingConfig, CONFIG, build_model, compile_model, make_loss, loss_terms_numpy, tensorflow, architecture_spec, canonical_hash
from autonomous_scenarios.training.baselines import constant_velocity, GoalAwareKinematic, fit_ridge, ridge_positions, select_ridge, choose_alpha, ALPHAS
from autonomous_scenarios.generation.inference import PrefixEvent, ModelHandle, InferenceFailure, generate, model_inputs, physical_future
from autonomous_scenarios.evaluation.trajectory_metrics import positions, derivatives, physical_metrics, factual_metrics, crossing_proxy, achieved_goal, stage_metrics
from autonomous_scenarios.evaluation.control_metrics import fingerprint, pair_distances, response_metrics, distribution_comparison, duplicate_relations, local_reference_ids, diversity_levels, nearest_reference_distances
from autonomous_scenarios.evaluation.context_metrics import evaluate_context

@dataclass(frozen=True)
class DataBatch:
    fold:int
    role:str
    event_ids:tuple
    inputs:np.ndarray
    normalized_prefix:np.ndarray
    normalized_goals:np.ndarray
    normalized_increments:np.ndarray
    absolute_future:np.ndarray
    scaled_offsets:np.ndarray
    raw_prefix:np.ndarray
    p29:np.ndarray
    factual_goals:np.ndarray

def fixture(n=8):
    t = np.arange(80) * 0.1
    i = np.arange(n)[:, None]
    x = np.zeros((n, 80, 4))
    x[:, :, 0] = 17 + 0.1 * i + (0.1 + 0.01 * i) * t + 0.01 * t * t
    x[:, :, 1] = 100 + i + (9 + 0.1 * i) * t + (0.02 + 0.001 * i) * t * t
    x[:, :, 2] = 9 + 0.1 * i + (0.04 + 0.002 * i) * t
    x[:, :, 3] = 0.04 + 0.002 * i + 0.0001 * t
    return x

def scalers(fold=1):
    x = fixture()
    s = fit_fold_scalers(x, [f'e{i}' for i in range(len(x))])
    s.update(fold=fold, protocol_sha256=PROTOCOL_SHA)
    for key in ('input', 'goal', 'increments', 'offset'):
        s[key]['statistics_sha256'] = canonical_hash(s[key])
    return s

def batch(role='TRAIN', fold=1, start=0, n=4, s=None):
    s = scalers(fold) if s is None else s
    x = fixture(n) + start
    d = derive_targets(x)
    h = normalize_inputs(x[:, :30], s)
    g = normalize_goals(d['factual_goal'], s)
    return DataBatch(fold, role, tuple((f'e{i + start}' for i in range(n))), np.concatenate((h, np.broadcast_to(g[:, None, None], (n, 30, 1))), axis=2), h, g, normalize_increments(d['future_increments'], s), d['future_absolute'], d['future_offsets'] / s['offset']['std'], x[:, :30], d['p29'], d['factual_goal'])

def linear_prefix(vx=0.0, vy=10.0):
    h = np.zeros((30, 4))
    t = np.arange(30) * 0.1
    h[:, 0] = 2 + vx * t
    h[:, 1] = 100 + vy * t
    return h

class ArchitectureTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.c = build_model(True, 42)
        cls.u = build_model(False, 42)

    def test_conditioned_shape_and_actual_parameter_count(self):
        self.assertEqual(self.c.input_shape, (None, 30, 5))
        self.assertEqual(self.c.output_shape, (None, 50, 2))
        self.assertEqual(self.c.count_params(), 213092)

    def test_unconditioned_shape_and_actual_parameter_count(self):
        self.assertEqual(self.u.input_shape, (None, 30, 4))
        self.assertEqual(self.u.output_shape, (None, 50, 2))
        self.assertEqual(self.u.count_params(), 212580)

    def test_two128_blocks_and_no_added_layers(self):
        for m in (self.c, self.u):
            self.assertEqual([type(l).__name__ for l in m.layers], ['LSTM', 'LSTM', 'Dense', 'Reshape'])
            self.assertEqual([l.units for l in m.layers[:2]], [128, 128])
            self.assertTrue(m.layers[0].return_sequences)
            self.assertFalse(m.layers[1].return_sequences)
            self.assertTrue(all((l.dropout == l.recurrent_dropout == 0 for l in m.layers[:2])))

    def test_seed_initialization_fresh_and_repeatable_no_pretrained_lookup(self):
        with patch('tensorflow.keras.models.load_model', side_effect=AssertionError('Unexpected weight reuse')):
            a = build_model(True, 42)
            b = build_model(True, 42)
        for x, y in zip(a.get_weights(), b.get_weights()):
            np.testing.assert_array_equal(x, y)
        a.layers[-2].bias.assign(np.ones(100))
        self.assertFalse(np.array_equal(a.get_weights()[-1], b.get_weights()[-1]))

    def test_seed_outside_prespecified_set_refused(self):
        with self.assertRaises(ValueError):
            build_model(True, 99)

    def test_architecture_and_configuration_hashing(self):
        self.assertEqual(CONFIG.digest, TrainingConfig().digest)
        self.assertNotEqual(canonical_hash(architecture_spec(True)), canonical_hash(architecture_spec(False)))
        with self.assertRaises(ValueError):
            TrainingConfig(epochs=1)
        with self.assertRaises(FrozenInstanceError):
            CONFIG.epochs = 1

    def test_optimizer_compile_no_fit(self):
        m = compile_model(build_model(False, 42), scalers())
        self.assertEqual(type(m.optimizer).__name__, 'Adam')
        self.assertAlmostEqual(float(m.optimizer.learning_rate.numpy()), 0.001)
        self.assertEqual(int(m.optimizer.iterations.numpy()), 0)

    def test_tensor_loss_matches_numpy_and_zero_identity(self):
        s = scalers()
        z = np.zeros((2, 50, 2))
        p = np.arange(200.0).reshape(2, 50, 2) / 100
        self.assertAlmostEqual(float(make_loss(s)(z, p)), loss_terms_numpy(z, p, s)['total'], places=11)
        self.assertEqual(float(make_loss(s)(z, z)), 0)

    def test_position_and_increment_terms_independently_checked(self):
        s = scalers()
        z = np.zeros((1, 50, 2))
        p = z.copy()
        p[0, 0, 0] = 1
        a = loss_terms_numpy(z, p, s)
        self.assertAlmostEqual(a['increment_per_event'][0], 0.01)
        self.assertAlmostEqual(a['position_per_event'][0], 0.5 * (s['increments']['std'][0] / s['offset']['std'][0]) ** 2)
        p[0, 1, 0] = -1
        b = loss_terms_numpy(z, p, s)
        self.assertAlmostEqual(b['increment_per_event'][0], 0.02)
        self.assertLess(b['position_per_event'][0], a['position_per_event'][0])

    def test_loss_scales_are_prespecified_constants(self):
        s = scalers()
        loss = make_loss(s)
        s['offset']['std'][0] *= 100
        z = np.zeros((1, 50, 2))
        p = np.ones_like(z)
        self.assertNotAlmostEqual(float(loss(z, p)), loss_terms_numpy(z, p, s)['total'])

    def test_synthetic_gradient_smoke_no_optimizer_step_or_saved_weights(self):
        tf = tensorflow()
        s = scalers()
        m = build_model(True, 42)
        x = np.ones((1, 30, 5), np.float32)
        target = np.zeros((1, 50, 2))
        before = [w.numpy().copy() for w in m.weights]
        with tf.GradientTape() as tape:
            value = make_loss(s)(target, m(x, training=True))
        gradients = tape.gradient(value, m.trainable_weights)
        self.assertTrue(all((g is not None and np.isfinite(g.numpy()).all() for g in gradients)))
        for w, old in zip(m.weights, before):
            np.testing.assert_array_equal(w.numpy(), old)

    def test_untrained_fixture_inference_repeat_only(self):
        h = linear_prefix()
        e = PrefixEvent('synthetic', 1, 1, h)
        model = ModelHandle(self.c, 1, 42, True, 'fixture', 'NON-EXPERIMENTAL')
        a, ma = generate(e, 12.0, model, scalers())
        b, mb = generate(e, 12.0, model, scalers())
        np.testing.assert_array_equal(a, b)
        self.assertEqual(ma['input_sha256'], mb['input_sha256'])

    def test_single_batch_neural_fixture_equivalence(self):
        x = np.ones((1, 30, 5), np.float64)
        a = self.c(x, training=False).numpy()
        b = self.c(np.repeat(x, 2, axis=0), training=False).numpy()
        np.testing.assert_allclose(a[0], b[0], rtol=1e-06, atol=1e-06)

    def test_nonexperimental_compiled_checkpoint_serialization(self):
        tf = tensorflow()
        m = compile_model(build_model(True, 42), scalers())
        x = np.zeros((1, 30, 5), np.float32)
        a = m(x, training=False).numpy()
        with tempfile.TemporaryDirectory(prefix='NON_EXPERIMENTAL_experiment_') as d:
            p = Path(d) / 'NON_EXPERIMENTAL_random_weights.keras'
            m.save(p)
            reloaded = tf.keras.models.load_model(p, compile=False)
            self.assertEqual(reloaded.count_params(), 213092)
            np.testing.assert_array_equal(a, reloaded(x, training=False).numpy())

class InterfaceAndLoaderTests(unittest.TestCase):

    def test_goal_change_only_fifth_channel_no_clipping(self):
        h = fixture(1)[:, :30]
        s = scalers()
        a, _ = model_inputs(h, [5], s)
        b, _ = model_inputs(h, [100000], s)
        np.testing.assert_array_equal(a[:, :, :4], b[:, :, :4])
        self.assertFalse(np.array_equal(a[:, :, 4], b[:, :, 4]))
        self.assertEqual(b[0, 0, 4], normalize_goals(np.array([100000]), s)[0])

    def test_goal_same_fold_repeat_and_different_fold_scalers(self):
        h = fixture(1)[:, :30]
        s = scalers()
        a, _ = model_inputs(h, [12], s)
        np.testing.assert_array_equal(a, model_inputs(h, [12], s)[0])
        t = copy.deepcopy(s)
        t['fold'] = 2
        t['goal']['mean'][0] += 2
        t['goal'].pop('statistics_sha256')
        t['goal']['statistics_sha256'] = canonical_hash(t['goal'])
        self.assertNotEqual(a[0, 0, 4], model_inputs(h, [12], t)[0][0, 0, 4])

    def test_full80_input_and_nonfinite_goal_refused(self):
        with self.assertRaises(ValueError):
            model_inputs(fixture(1), [12], scalers())
        with self.assertRaises(ValueError):
            model_inputs(fixture(1)[:, :30], [np.nan], scalers())

    def test_inverse_one_step_constant_displacement_seam_order_and_dtype(self):
        s = scalers()
        delta = np.tile([0.1, 1.0], (50, 1))
        z = (delta - s['increments']['mean']) / s['increments']['std']
        p = physical_future(z, [2.0, 100.0], s)
        self.assertEqual(p.dtype, np.float64)
        np.testing.assert_allclose(p[0], [2.1, 101])
        np.testing.assert_allclose(p[-1], [7.0, 150.0])
        np.testing.assert_allclose(p[0] - [2, 100], delta[0])

    def test_single_batch_inversion_equivalence(self):
        s = scalers()
        z = np.zeros((50, 2), np.float32)
        p = np.array([2.0, 100.0])
        np.testing.assert_array_equal(physical_future(z, p, s), physical_future(z[None], p[None], s)[0])

    def test_nonfinite_or_wrong_output_shape_retained_as_error(self):
        with self.assertRaises(ValueError):
            physical_future(np.full((50, 2), np.nan), [0, 0], scalers())
        with self.assertRaises(ValueError):
            physical_future(np.zeros((49, 2)), [0, 0], scalers())

    def test_inference_does_not_read_future_context_or_phase(self):

        def net(x, training=False):
            self.assertEqual(x.shape, (1, 30, 5))
            return np.zeros((1, 50, 2))
        with patch('builtins.open', side_effect=AssertionError('No source/context file opening')):
            f, m = generate(PrefixEvent('fixture', 1, 1, linear_prefix()), 12, ModelHandle(net, 1, 42, True, 'f', 'NON-EXPERIMENTAL'), scalers())
        self.assertFalse(m['context_input'])
        self.assertFalse(m['phase_input'])
        self.assertFalse(m['reference_future_looked_up'])
        self.assertEqual(f.shape, (50, 2))

    def test_inference_wrong_fold_or_protocol_refused(self):
        e = PrefixEvent('fixture', 1, 1, linear_prefix())
        m = ModelHandle(lambda x, training: np.zeros((1, 50, 2)), 2, 42, True, 'f', 'NON-EXPERIMENTAL')
        with self.assertRaises(ValueError):
            generate(e, 10, m, scalers())

    def test_failed_inference_preserves_returned_nonfinite_arrays(self):
        output = np.full((1, 50, 2), np.nan)
        e = PrefixEvent('synthetic', 1, 1, linear_prefix())
        m = ModelHandle(lambda x, training: output, 1, 42, True, 'f', 'NON-EXPERIMENTAL')
        with self.assertRaises(InferenceFailure) as failure:
            generate(e, 10, m, scalers())
        np.testing.assert_array_equal(failure.exception.raw_prediction, output)
        self.assertEqual(failure.exception.metadata['status'], 'FAILED_NO_REPLACEMENT')

class BaselineTests(unittest.TestCase):

    def test_stationary_cv(self):
        np.testing.assert_allclose(constant_velocity(linear_prefix(0, 0)), np.tile([2, 100], (50, 1)), rtol=0, atol=64 * np.finfo(float).eps * 100)

    def test_linear_cv_xy_horizon_and_observed_only(self):
        h = linear_prefix(2, 10)
        p = constant_velocity(h)
        self.assertEqual(p.shape, (50, 2))
        np.testing.assert_allclose(p[0], h[29, :2] + [0.2, 1.0])
        np.testing.assert_allclose(p[-1], h[29, :2] + [10, 50])

    def test_goalaware_exact_final_second_speed_and_repeat(self):
        b = GoalAwareKinematic(1, tuple(np.zeros(50)), ('train',), 'fixture')
        h = linear_prefix()
        for c in (0.0, 5.0, 15.0, 100.0):
            p = b.predict(h, c)
            self.assertAlmostEqual(achieved_goal(p), c, places=11)
            np.testing.assert_array_equal(p, b.predict(h, c))

    def test_ridge_deterministic_and_input_target_shapes(self):
        t = batch()
        a = fit_ridge(t, 0.1)
        b = fit_ridge(t, 0.1)
        self.assertEqual(a.coefficients.shape, (121, 100))
        np.testing.assert_array_equal(a.coefficients, b.coefficients)

    def test_ridge_intercept_unpenalized_constant_target(self):
        b = batch()
        b = replace(b, scaled_offsets=np.full((4, 50, 2), 7.0))
        r = fit_ridge(b, 10)
        np.testing.assert_allclose(r.coefficients, 0)
        np.testing.assert_allclose(r.intercept, 7)

    def test_ridge_exact_grandmean_objective_normal_equation(self):
        t = batch()
        r = fit_ridge(t, 0.1)
        x = np.column_stack((t.normalized_prefix.reshape(4, 120), t.normalized_goals))
        y = t.scaled_offsets.reshape(4, 100)
        res = x @ r.coefficients + r.intercept - y
        np.testing.assert_allclose(x.T @ res / (4 * 100) + 0.1 * r.coefficients, 0, atol=1e-10)
        np.testing.assert_allclose(res.mean(axis=0), 0, atol=1e-10)

    def test_ridge_physical_offsets_no_mean_added(self):
        s = scalers()
        r = fit_ridge(batch(), 0.1)
        h = batch()
        p = ridge_positions(r, h.normalized_prefix, h.normalized_goals, h.p29, s)
        expected = r.predict_scaled(np.column_stack((h.normalized_prefix.reshape(4, 120), h.normalized_goals))).reshape(4, 50, 2) * s['offset']['std'] + h.p29[:, None]
        np.testing.assert_array_equal(p, expected)

    def test_alpha_grid_exact_tie_larger_and_no_outer_selection(self):
        self.assertEqual(ALPHAS, (0.01, 0.1, 1.0, 10.0))
        self.assertEqual(choose_alpha({a: 1 for a in ALPHAS}), 10)
        with self.assertRaises(PermissionError):
            select_ridge(batch(), batch('OUTER', start=20), scalers())
        with self.assertRaises(PermissionError):
            fit_ridge(batch('VALIDATION'), 0.1)

    def test_ridge_synthetic_inner_selection_only(self):
        a, receipt = select_ridge(batch(), batch('VALIDATION', start=20, n=2), scalers())
        self.assertIn(a.alpha, ALPHAS)
        self.assertEqual(receipt['role'], 'VALIDATION')

class PositionMetricsTests(unittest.TestCase):

    def test_raw_derivatives_constant_velocity_no_padding(self):
        h = linear_prefix(2, 10)
        p = constant_velocity(h)
        m = physical_metrics(h, p)
        self.assertAlmostEqual(m['longitudinal_speed_m_s']['mean'], 10)
        self.assertAlmostEqual(m['lateral_rate_m_s']['mean'], 2)
        self.assertEqual(m['backward_longitudinal_intervals'], 0)
        self.assertEqual(m['physical_acceptance'], None)

    def test_quadratic_acceleration_and_cubic_jerk(self):
        t = np.arange(80) * 0.1
        p = np.column_stack((t * 0, 0.5 * 2 * t * t + 1 / 6 * 3 * t ** 3))
        d = derivatives(p)
        np.testing.assert_allclose(d['jerk'][:, 1], 3, atol=2e-10)
        self.assertEqual(d['jerk_endpoints'][27], 30)

    def test_seam_jump_correct_endpoint_velocity_acceleration_jerk(self):
        h = linear_prefix()
        p = constant_velocity(h)
        p[:, 1] += 5
        m = physical_metrics(h, p)
        self.assertAlmostEqual(m['seam_displacement_m'][1], 6)
        self.assertAlmostEqual(m['seam_velocity_change_m_s'][1], 50)
        self.assertAlmostEqual(m['seam_acceleration_m_s2'][1], 500)
        self.assertAlmostEqual(m['seam_jerk_m_s3'][1], 5000)

    def test_backward_roundoff_tolerance_no_repair(self):
        h = linear_prefix()
        p = constant_velocity(h)
        p[1, 1] = p[0, 1] - 1
        self.assertEqual(physical_metrics(h, p)['backward_longitudinal_intervals'], 1)
        self.assertEqual(p[1, 1], p[0, 1] - 1)

    def test_oneframe_merge_derivatives_null_not_zero(self):
        m = stage_metrics(positions(linear_prefix(), constant_velocity(linear_prefix())))['merge']
        self.assertEqual(m['frames'], 1)
        self.assertIsNone(m['longitudinal_speed_m_s']['mean'])
        self.assertIsNone(m['jerk_m_s3']['RMS'])

    def test_factual_metrics_exact_match_and_horizon(self):
        h = linear_prefix()
        p = constant_velocity(h)
        m = factual_metrics(h, p, p, 10)
        self.assertEqual(m['ADE_5s_m'], 0)
        self.assertEqual(m['FDE_m'], 0)
        self.assertAlmostEqual(m['goal_error_m_s'], 0, places=11)
        shifted = p + [1, 2]
        m = factual_metrics(h, shifted, p, 10)
        self.assertAlmostEqual(m['ADE_5s_m'], np.sqrt(5))
        self.assertEqual(m['axis_MAE_m'], [1, 2])
        self.assertEqual(len(m['horizons']), 5)

    def test_crossing_proxy_direction_linear_interpolation_recrossing(self):
        p = np.zeros((4, 2))
        p[:, 0] = [-1, 1, -1, 1]
        m = crossing_proxy(p, 0, 1)
        np.testing.assert_allclose(m['forward_times_s'], [0.05, 0.25])
        self.assertEqual(m['recrossings'], 1)
        self.assertFalse(m['map_certified'])

    def test_crossing_already_or_never_retained(self):
        self.assertEqual(crossing_proxy(np.ones((3, 2)), 0, 1)['status'], 'already_crossed_at_start')
        self.assertEqual(crossing_proxy(-np.ones((3, 2)), 0, 1)['status'], 'never_crossed')

class ControlMetricsTests(unittest.TestCase):

    def test_monotone_condition_fixture_not_learned_result(self):
        h = linear_prefix()
        b = GoalAwareKinematic(1, tuple(np.zeros(50)), ('train',), 'fixture')
        c = np.array([5, 10, 15, 20])
        f = np.array([b.predict(h, x) for x in c])
        m = response_metrics(h, c, f)
        self.assertEqual(m['diagnostic_pattern'], 'increasing')
        self.assertAlmostEqual(m['response_slope'], 1)
        self.assertEqual(len(m['adjacent_comparisons']), 3)
        self.assertEqual(len(m['pairwise_comparisons']), 6)

    def test_ignored_condition_duplicates_null_rank(self):
        h = linear_prefix()
        p = np.repeat(constant_velocity(h)[None], 4, axis=0)
        m = response_metrics(h, [5, 10, 15, 20], p)
        self.assertEqual(m['diagnostic_pattern'], 'unchanged')
        self.assertEqual(m['adjacent_ties'], 3)
        self.assertEqual(m['response_slope'], 0)
        self.assertIsNone(m['rank_correlation'])

    def test_reverse_condition_fixture_inversions(self):
        h = linear_prefix()
        b = GoalAwareKinematic(1, tuple(np.zeros(50)), ('train',), 'fixture')
        c = np.array([5, 10, 15, 20])
        m = response_metrics(h, c, np.array([b.predict(h, 25 - x) for x in c]))
        self.assertEqual(m['diagnostic_pattern'], 'reversing')
        self.assertEqual(m['adjacent_inversions'], 3)
        self.assertLess(m['response_slope'], 0)

    def test_duplicate_fingerprints_signed_zero_and_referencecopies(self):
        a = np.zeros((50, 2))
        b = -a
        self.assertEqual(fingerprint(a), fingerprint(b))
        r = duplicate_relations([a, b], ['a', 'b'], [a], ['reference'])
        self.assertEqual(r['exact_unique_outputs'], 1)
        self.assertEqual(r['duplicate_records_beyond_first'], 1)
        self.assertEqual(r['exact_reference_copies']['b'], ['reference'])

    def test_one_numerical_difference_not_binary_novelty(self):
        a = np.zeros((50, 2))
        b = a.copy()
        b[0, 0] = 1e-12
        self.assertNotEqual(fingerprint(a), fingerprint(b))
        self.assertIsNone(pair_distances(linear_prefix(), a, linear_prefix(), b)['binary_near_duplicate'])

    def test_translation_removal_and_anchored_shape(self):
        h = linear_prefix()
        f = constant_velocity(h)
        g = f + [2, 10]
        m = pair_distances(h, f, h, g)
        self.assertGreater(m['mean_pointwise_2D_m'], 0)
        self.assertAlmostEqual(m['translation_insensitive_shape_RMS_m'], 0, places=12)

    def test_distribution_units_ecdf_no_pvalues(self):
        m = distribution_comparison([0, 1, 2], [1, 2, 3])
        self.assertAlmostEqual(m['Wasserstein_physical_unit'], 1)
        self.assertAlmostEqual(m['KS_descriptive_statistic'], 1 / 3)
        self.assertIsNone(m['p_value'])
        self.assertFalse(m['independence_assumed'])

    def test_local_reference_goal_selection_sorted_ties(self):
        ids = [f'id{i:02d}' for i in range(20)]
        r = local_reference_ids(ids, [10.0] * 20, 12)
        self.assertEqual([x[0] for x in r], ids[:5])

    def test_diversity_split_within_vs_between_prefix(self):
        h = linear_prefix()
        f = constant_velocity(h)
        r = [{'event_id': e, 'record_id': str(i), 'prefix': h, 'future': f} for i, e in enumerate(('a', 'a', 'b'))]
        m = diversity_levels(r)
        self.assertEqual(len(m['within_prefix_condition_driven']), 1)
        self.assertEqual(len(m['between_prefix_input_driven']), 2)
        self.assertFalse(m['stochastic_diversity'])

    def test_nearest_reference_explicit_training_population(self):
        h = linear_prefix()
        f = constant_velocity(h)
        m = nearest_reference_distances(h, f, [('b', h, f + 1), ('a', h, f)])
        self.assertEqual(m['mean_pointwise_2D_m']['reference_id'], 'a')

class ContextTests(unittest.TestCase):

    def context(self):
        rec = 1
        h = linear_prefix()
        f = constant_velocity(h)
        neighbors = {}
        for side, dy in [('leader', 20), ('follower', -10)]:
            cutoff = {'track_id': side, 'length_m': 4.0}
            replay = [{'track_id': side, 'global_time_ms': i * 100, 'recording_epoch_ms': rec, 'length_m': 4.0, 'position_m': (p + [0, dy]).tolist()} for i, p in enumerate(f)]
            neighbors[side] = {'cutoff': cutoff, 'replay': replay, 'replay_times_ms': list(np.arange(50) * 100), 'missing_reason': None}
        return (f, {'event_id': 'fixture', 'recording_epoch_ms': rec, 'ego_cutoff': {'length_m': 5.0}, 'neighbors': neighbors})

    def test_front_center_clearance_exact(self):
        f, c = self.context()
        m = evaluate_context(f, c)
        self.assertEqual(m['neighbors']['leader']['longitudinal_clearance_m']['mean'], 16)
        self.assertEqual(m['neighbors']['follower']['longitudinal_clearance_m']['mean'], 5)
        self.assertFalse(m['safety_certificate'])

    def test_missing_context_retained_and_no_future_neighbor_reselection(self):
        f, c = self.context()
        c['neighbors']['leader']['replay'][0] = None
        m = evaluate_context(f, c)
        self.assertEqual(m['neighbors']['leader']['missing_frames'], 1)
        self.assertIsNone(m['neighbors']['leader']['clearance_by_frame_m'][0])

    def test_wrong_recording_or_identity_replay_refused(self):
        f, c = self.context()
        c['neighbors']['leader']['replay'][0]['track_id'] = 'different'
        with self.assertRaises(ValueError):
            evaluate_context(f, c)

if __name__ == '__main__':
    unittest.main()
