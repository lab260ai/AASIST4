"""Check the classic backend against the original local SSL-AASIST implementation."""
import ast
from pathlib import Path
import unittest
from typing import Union

import torch
from torch import nn
import torch.nn.functional as F

from models.aasist_classic import ClassicAASIST

SOURCE = Path(__file__).resolve().parents[1] / 'deepfake_models_for_comparison/models/SSL_Anti-spoofing/model.py'


class IdentitySSL(nn.Module):
    out_dim = 1024

    def __init__(self, device):
        super().__init__()

    def extract_feat(self, x):
        return x


def original_model():
    tree = ast.parse(SOURCE.read_text())
    tree.body = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name != 'SSLModel']
    scope = {'torch': torch, 'nn': nn, 'F': F, 'Tensor': torch.Tensor, 'Union': Union, 'SSLModel': IdentitySSL}
    exec(compile(tree, str(SOURCE), 'exec'), scope)
    return scope['Model'](None, 'cpu')


class ClassicAASISTTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_same_logits_as_original_with_same_weights(self):
        torch.manual_seed(42)
        original = original_model().eval()
        head = ClassicAASIST().eval()
        head.load_state_dict({k: v for k, v in original.state_dict().items() if not k.startswith(('LL.', 'ssl_model.'))})
        x = torch.randn(2, 201, 1024)
        with torch.no_grad():
            torch.testing.assert_close(head(original.LL(x)), original(x), rtol=0, atol=0)

    def test_training_forward_backward_and_two_paths(self):
        head = ClassicAASIST().train()
        x = torch.randn(2, 201, 128, requires_grad=True)
        loss = F.cross_entropy(head(x), torch.tensor([0, 1]))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertIsNotNone(head.HtrgGAT_layer_ST11.att_proj.weight.grad)
        self.assertIsNotNone(head.HtrgGAT_layer_ST21.att_proj.weight.grad)

    def test_same_seed_repeats_and_different_seed_changes_initialization(self):
        states = []
        for seed in (42, 42, 43):
            torch.manual_seed(seed)
            states.append(ClassicAASIST().state_dict())
        self.assertTrue(all(torch.equal(states[0][n], states[1][n]) for n in states[0]))
        self.assertFalse(torch.equal(states[0]['out_layer.weight'], states[2]['out_layer.weight']))


if __name__ == '__main__':
    unittest.main()
