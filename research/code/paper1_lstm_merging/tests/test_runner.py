import tempfile,json,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from autonomous_scenarios.training import train_models as runner
from autonomous_scenarios.training.artifacts import model_path

class PortableRunnerTests(unittest.TestCase):
    def test_dry_run_does_not_spawn_or_fit(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);cat=SimpleNamespace(project=p)
            with patch.object(runner,'Catalog',return_value=cat),patch.object(runner.subprocess,'Popen',side_effect=AssertionError('Fit launched')):
                runner.run(p,p/'runs/models',dry=True)
            self.assertFalse((p/'runs').exists())
    def test_valid_completed_run_skipped_and_worker_module_explicit(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);root=p/'runs/models';cat=SimpleNamespace(project=p);done=model_path(root,'conditioned',1,42);done.mkdir(parents=True);(done/'complete.json').write_text('{}')
            proc=SimpleNamespace(stdout=iter([]),wait=lambda:0)
            with patch.object(runner,'Catalog',return_value=cat),patch.object(runner,'verify_run') as verify,patch.object(runner,'finalize'),patch.object(runner.subprocess,'Popen',return_value=proc) as popen:
                runner.run(p,root)
            self.assertEqual(popen.call_count,26)
            for call in popen.call_args_list:
                args=call.args[0];self.assertEqual(args[args.index('-m')+1],'autonomous_scenarios.training.train_models');self.assertIn('--worker',args)
            self.assertEqual((done/'complete.json').read_text(),'{}');self.assertGreaterEqual(verify.call_count,27)
    def test_corrupt_completed_receipt_aborts_without_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);root=p/'runs/models';done=model_path(root,'conditioned',1,42);done.mkdir(parents=True);(done/'complete.json').write_text('{}')
            with patch.object(runner,'Catalog',return_value=SimpleNamespace(project=p)),patch.object(runner,'verify_run',side_effect=ValueError('hash differs')),patch.object(runner.subprocess,'Popen',side_effect=AssertionError('Fit launched')):
                with self.assertRaises(ValueError):runner.run(p,root)
            self.assertEqual((done/'complete.json').read_text(),'{}')
    def test_partial_run_quarantined_and_fresh_worker_invoked(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);root=p/'runs/models';partial=model_path(root,'conditioned',1,42);partial.mkdir(parents=True);(partial/'contract.json').write_text('{"x":1}');(partial/'partial.keras').write_bytes(b'not real weights')
            with patch.object(runner,'Catalog',return_value=SimpleNamespace(project=p)),patch.object(runner,'contract',return_value={'x':1}),patch.object(runner,'verify_run'),patch.object(runner,'finalize'),patch.object(runner.subprocess,'Popen',return_value=SimpleNamespace(stdout=iter([]),wait=lambda:0)) as popen:
                runner.run(p,root)
            self.assertEqual(popen.call_count,27);self.assertEqual(len(list((root/'incomplete').glob('*/partial.keras'))),1)
            self.assertFalse(partial.exists());self.assertNotIn('--warm-start',popen.call_args_list[0].args[0])
    def test_unsafe_run_root_refused(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            with patch.object(runner,'Catalog',return_value=SimpleNamespace(project=p)):
                with self.assertRaises(ValueError):runner.run(p,p,dry=True)
if __name__=='__main__':unittest.main()
