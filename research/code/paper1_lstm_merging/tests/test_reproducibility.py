"""Scientific isolation and portable orchestration contracts."""
import unittest,json,tempfile,copy,ast
from pathlib import Path
from unittest.mock import patch
import numpy as np
from autonomous_scenarios.training.dataset import Catalog,project_root,source_view
from autonomous_scenarios.training.data import observed_prefix,read_csv,check_disjoint,fold_indices,PROTOCOL_SHA,sha
from autonomous_scenarios.training.scaling import fit_fold_scalers,integrate_normalized_increments,normalize_increments,derive_targets
from autonomous_scenarios.training.artifacts import matrix,verify_models,atomic_json,CPU_POLICY
from autonomous_scenarios.generation.plan import tasks
from test_trajectory_system import fixture

class DatasetTests(unittest.TestCase):
    def test_memberships_overlap_embargo_and_test_once(self):
        c=project_root()/'configs';entries=json.loads((c/'events.json').read_text());roles=read_csv(c/'fold_assignments.csv');o=check_disjoint(entries,roles)
        outer=[r['event_id'] for r in roles if r['role']=='outer_evaluation'];self.assertEqual(len(outer),315);self.assertEqual(len(set(outer)),315)
        self.assertEqual([o[str(f)]['counts']['OUTER'] for f in (1,2,3)],[103,97,115]);self.assertEqual(len({r['event_id'] for r in roles if r['role']=='embargo'}),13)
    def test_plan_identity_controls_and_quotas(self):
        rows=read_csv(project_root()/'configs/scenario_plan.csv');groups={}
        for r in rows:groups.setdefault(r['source_event_id'],[]).append(r)
        self.assertEqual(len(rows),200);self.assertEqual(len(groups),50)
        for g in groups.values():self.assertEqual([float(r['goal_quantile']) for r in g],[.2,.4,.6,.8]);self.assertTrue(np.all(np.diff([float(r['goal_m_s']) for r in g])>0))
        self.assertEqual([sum(int(g[0]['fold'])==f for g in groups.values()) for f in (1,2,3)],[17,16,17])
    def test_configuration_hash(self):self.assertEqual(sha(project_root()/'configs/experiment.json'),PROTOCOL_SHA)
    def test_future_mutation_cannot_change_observed_prefix(self):
        x=fixture();a=observed_prefix(x[:,:30]);x[:,30:]+=10000;np.testing.assert_array_equal(a,observed_prefix(x[:,:30]))
    def test_every_scaler_is_independent_of_validation_and_test(self):
        x=fixture(12);a=fit_fold_scalers(x[:8],[str(i) for i in range(8)]);x[8:]+=100000;b=fit_fold_scalers(x[:8],[str(i) for i in range(8)]);self.assertEqual(a,b)
    def test_target_roundtrip(self):
        x=fixture();t=derive_targets(x);s=fit_fold_scalers(x,[str(i) for i in range(len(x))]);z=normalize_increments(t['future_increments'],s)
        np.testing.assert_allclose(integrate_normalized_increments(z,t['p29'],s),x[:,30:,:2],rtol=1e-12,atol=1e-10)
    def test_training_refuses_outer_and_embargo_before_read(self):
        cat=object.__new__(Catalog)
        with patch.object(cat,'batch',side_effect=AssertionError('Data opened')):
            for role in ('OUTER','EMBARGO'):
                with self.assertRaises(PermissionError):cat.training(1,role,True)
    def test_outer_requires_all_models_before_data_read(self):
        cat=object.__new__(Catalog);cat.project=Path('nonexistent')
        with patch.object(cat,'observed',side_effect=AssertionError('Data opened')):
            with self.assertRaises(PermissionError):cat.outer(1,True,None)
    def test_observed_loader_never_opens_targets_or_context(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'prefix.npz';np.savez(p,normalized_prefix=np.zeros((1,30,4)))
            cat=object.__new__(Catalog)
            with patch.object(cat,'read',return_value=p) as reader:
                cat.observed(1,'OUTER');reader.assert_called_once_with('fold1/OUTER/prefix.npz')

class RunnerTests(unittest.TestCase):
    def test_serial_matrix(self):
        m=matrix();self.assertEqual(len(m),18);self.assertEqual(len(set(m)),18);self.assertEqual(m[0],('conditioned',1,42));self.assertEqual(m[-1],('unconditioned',3,44))
    def test_generation_matrix(self):self.assertEqual(len(tasks()),27)
    def test_cpu_policy(self):self.assertEqual(CPU_POLICY['CUDA_VISIBLE_DEVICES'],'-1');self.assertEqual(CPU_POLICY['TF_ENABLE_ONEDNN_OPTS'],'0');self.assertEqual(CPU_POLICY['TF_NUM_INTRAOP_THREADS'],'1')
    def test_atomic_and_overwrite_refusal(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'receipt.json';atomic_json(p,{'x':1},exclusive=True)
            with self.assertRaises(FileExistsError):atomic_json(p,{'x':2},exclusive=True)
            self.assertEqual(json.loads(p.read_text()),{'x':1})
    def test_evaluation_has_no_fitting_calls(self):
        for name in ('evaluation/evaluate_models.py','generation/generate_scenarios.py'):
            tree=ast.parse((project_root()/'autonomous_scenarios'/name).read_text(encoding='utf-8-sig'))
            self.assertFalse(any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ('fit','train_on_batch','apply_gradients') for n in ast.walk(tree)))
if __name__=='__main__':unittest.main()
