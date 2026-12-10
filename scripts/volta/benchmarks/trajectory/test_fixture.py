import importlib.util
from pathlib import Path
import tempfile
import unittest

import torch
from safetensors.torch import save_file, load_file

spec = importlib.util.spec_from_file_location('trajectory_assemble', Path(__file__).with_name('assemble.py'))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class FixtureTests(unittest.TestCase):
    def test_exact_noise_and_positive_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def put(name, **values):
                save_file(values, str(root / (name + '.safetensors')))
            put('initial', video=torch.ones(1,24,1,2,2), audio=torch.ones(1,32,2,1), sigmas=torch.tensor([1.,.5,0.]))
            put('layout', positions=torch.zeros(4,3,dtype=torch.float64), row_mod=torch.tensor([1,2,2,0],dtype=torch.int32))
            put('mod-1', row_mod=torch.tensor([1,5,5,0],dtype=torch.int32))
            put('time-0', times=torch.tensor([0.]))
            put('time-1', times=torch.tensor([.5,.8]))
            put('noise-0', video=torch.full((1,24,1,2,2),2.), audio=torch.full((1,32,2,1),3.))
            put('text-input-positive', states=torch.full((1,1,5120),4.))
            module.assemble(root, steps=2)
            result = load_file(str(root / 'inputs.safetensors'))
            self.assertTrue(torch.equal(result['step_noise'][0,:96],torch.full((96,),2.)))
            self.assertTrue(torch.equal(result['step_noise'][0,96:],torch.full((64,),3.)))
            self.assertTrue(torch.equal(result['times'][0],torch.zeros(2)))
            self.assertEqual(result['text_states'].mean().item(),4.)
            (root / 'noise-0.safetensors').unlink()
            with self.assertRaises(FileNotFoundError):
                module.assemble(root,steps=2)


if __name__ == '__main__':
    unittest.main()
