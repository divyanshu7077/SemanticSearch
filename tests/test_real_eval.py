"""Small generated fixtures validate the benchmark protocol, not real quality."""
import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location('run_real_eval', Path(__file__).resolve().parents[1] / 'eval' / 'run_real_eval.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_movielens_temporal_protocol(tmp_path):
    def item(i, title):
        return '|'.join([str(i), title, '', '', '', *(['0'] * 19)])
    (tmp_path / 'u.item').write_text('\n'.join(item(i, str(i)) for i in range(1, 5)), encoding='latin-1')
    (tmp_path / 'u.data').write_text('1\t1\t5\t1\n2\t2\t5\t2\n2\t4\t1\t3\n1\t2\t1\t4\n1\t3\t5\t5\n')
    class FakeEmbedder:
        def encode(self, texts, **kwargs):
            return np.array([[1., 0.], [0., 1.], [1., .1], [0., 1.]])
    result = module.movielens(tmp_path, FakeEmbedder(), 1)
    assert result['eligible_users'] == 1
    assert result['global_timestamp_cutoff'] == 5
    assert result['personalized']['recall@1'] == 1
