"""Verify the distributable code/configuration/result snapshot without local datasets."""
import json
from pathlib import Path
from .data import sha,PROTOCOL_SHA

def verify_snapshot(project):
    project=Path(project).resolve();p=project/'reproducibility_manifest.json'
    manifest=json.loads(p.read_text(encoding='utf-8-sig'))
    for group in ('config_files','implementation_files','result_files'):
        for relative,expected in manifest[group].items():
            path=(project/relative).resolve()
            if not path.is_relative_to(project) or not path.is_file() or sha(path)!=expected:raise ValueError('Public snapshot differs: '+relative)
    if sha(project/'configs/experiment.json')!=PROTOCOL_SHA:raise ValueError('Experiment configuration differs')
    return {'status':'PUBLIC_CODE_CONFIGURATION_RESULTS_VERIFIED','prepared_data_present':(project/'data/prepared/manifest.json').is_file(),'model_manifest_present':(project/'runs/models/manifest.json').is_file()}
