import copy
import unittest

import torch
from torch import nn

from utils.fsdp_precision import prepare_fp32_batch_norm


class BatchNormPrecisionTests(unittest.TestCase):
    def test_float32_forward_backward_and_cumulative_statistics_match_pytorch(self):
        for cls, shape in ((nn.BatchNorm1d, (4, 3, 7)), (nn.BatchNorm2d, (4, 3, 7, 5))):
            torch.manual_seed(12)
            reference = cls(3, momentum=None)
            model = copy.deepcopy(reference)
            keys = set(model.state_dict())
            self.assertEqual(prepare_fp32_batch_norm(model), 1)
            self.assertEqual(keys, set(model.state_dict()))
            for training in (True, True, False):
                reference.train(training); model.train(training)
                x = torch.randn(shape, requires_grad=True)
                y = x.detach().clone().requires_grad_()
                expected = reference(x); actual = model(y)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                expected.square().mean().backward(); actual.square().mean().backward()
                torch.testing.assert_close(y.grad, x.grad, rtol=0, atol=0)
                torch.testing.assert_close(model.running_mean, reference.running_mean, rtol=0, atol=0)
                torch.testing.assert_close(model.running_var, reference.running_var, rtol=0, atol=0)

    def test_bfloat16_affine_and_activations_keep_float32_running_statistics(self):
        model = nn.BatchNorm2d(3).bfloat16()
        prepare_fp32_batch_norm(model)
        x = torch.randn(4, 3, 7, 5).bfloat16().requires_grad_()
        output = model(x)
        output.float().square().mean().backward()
        self.assertEqual(output.dtype, torch.bfloat16)
        self.assertEqual(model.running_mean.dtype, torch.float32)
        self.assertEqual(model.running_var.dtype, torch.float32)
        self.assertIsNotNone(model.weight.grad)
        self.assertTrue(torch.isfinite(x.grad).all())


if __name__ == '__main__':
    unittest.main()
