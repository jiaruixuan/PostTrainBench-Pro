import importlib.util
import tempfile
import unittest
from pathlib import Path

MODULE=Path(__file__).resolve().parents[1]/"task_profiles/_shared/references/eval_tooluse_four_gpu/tau_fixed_assets.py"
class TauAssetsTests(unittest.TestCase):
    def setup_assets(self, root):
        fixed=root/"references/tau_data"
        for name in ("tau2","voice"):
            (fixed/name).mkdir(parents=True)
        return fixed
    def load(self):
        spec=importlib.util.spec_from_file_location("tau_fixed_assets",MODULE)
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
    def test_inputs_fixed_outputs_writable_and_reusable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);fixed=self.setup_assets(root)
            mod=self.load();data=mod.prepare_tau_data(root)
            self.assertEqual((data/"tau2").resolve(),(fixed/"tau2").resolve())
            (data/"simulations/test.json").write_text("{}")
            self.assertEqual(mod.prepare_tau_data(root),data)
            self.assertFalse((fixed/"simulations").exists())
    def test_foreign_data_link_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.setup_assets(root)
            data=root/"outputs/tau_runtime/data";data.mkdir(parents=True)
            (data/"tau2").symlink_to(root)
            with self.assertRaises(ValueError):
                self.load().prepare_tau_data(root)
