import unittest,tempfile,json,shutil
from pathlib import Path
from autonomous_scenarios.training.snapshot import verify_snapshot
from autonomous_scenarios.training.dataset import project_root
from autonomous_scenarios.training.data import sha

class SnapshotTests(unittest.TestCase):
    def fixture(self,root):
        root=Path(root);(root/'configs').mkdir();shutil.copyfile(project_root()/'configs/experiment.json',root/'configs/experiment.json')
        (root/'reproducibility_manifest.json').write_text(json.dumps({'config_files':{'configs/experiment.json':sha(root/'configs/experiment.json')},'implementation_files':{},'result_files':{}}))
        return root
    def test_code_only_snapshot_reports_missing_local_artifacts(self):
        with tempfile.TemporaryDirectory() as d:
            r=verify_snapshot(self.fixture(d));self.assertFalse(r['prepared_data_present']);self.assertFalse(r['model_manifest_present'])
    def test_changed_configuration_refused(self):
        with tempfile.TemporaryDirectory() as d:
            r=self.fixture(d);(r/'configs/experiment.json').write_text('{}')
            with self.assertRaises(ValueError):verify_snapshot(r)
    def test_missing_public_file_refused(self):
        with tempfile.TemporaryDirectory() as d:
            r=self.fixture(d);(r/'configs/experiment.json').unlink()
            with self.assertRaises(ValueError):verify_snapshot(r)
if __name__=='__main__':unittest.main()
