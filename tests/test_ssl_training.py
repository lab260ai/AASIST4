import copy
import unittest

import torch
from torch import nn
from transformers import Wav2Vec2Config, Wav2Vec2Model, Wav2Vec2BertConfig, Wav2Vec2BertModel

from models.ssl_training import LoRALinear, configure_ssl_training
from models.wrappers import FullModel


class TinyEncoder(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        common = dict(hidden_size=16, num_hidden_layers=4, num_attention_heads=2,
                      intermediate_size=32, hidden_dropout=0., attention_dropout=0.,
                      activation_dropout=0., feat_proj_dropout=0., layerdrop=0., mask_time_prob=0.)
        if kind == 'xlsr':
            self.model = Wav2Vec2Model(Wav2Vec2Config(**common, conv_dim=(8, 8), conv_stride=(2, 2),
                conv_kernel=(3, 3), num_conv_pos_embeddings=4, num_conv_pos_embedding_groups=2))
        else:
            self.model = Wav2Vec2BertModel(Wav2Vec2BertConfig(**common,
                feature_projection_input_dim=8, conv_depthwise_kernel_size=7))

    def forward(self, inputs):
        if self.kind == 'xlsr':return self.model(input_values=inputs).last_hidden_state
        return self.model(input_features=inputs).last_hidden_state


class TinyHead(nn.Module):
    def __init__(self):
        super().__init__(); self.linear = nn.Linear(8, 2)

    def forward(self, features):
        return self.linear(features.mean(dim=1))


def make_tiny_model(kind, mode):
    model = FullModel(TinyEncoder(kind), nn.Linear(16, 8), TinyHead())
    configure_ssl_training(model, {'mode': mode, 'train_head': True,
                                  'lora': {'rank': 2, 'alpha': 4, 'dropout': 0.}})
    return model


def tiny_inputs(kind, device='cpu'):
    return torch.randn((2, 96) if kind == 'xlsr' else (2, 24, 8), device=device)


class SSLPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_lora_initializes_to_base_and_matches_low_rank_update(self):
        torch.manual_seed(5); base = nn.Linear(5, 3); layer = LoRALinear(base, rank=2, alpha=4, dropout=0.)
        inputs = torch.randn(4, 5)
        self.assertTrue(torch.equal(layer(inputs), base(inputs)))
        with torch.no_grad():layer.lora_B.fill_(0.25)
        expected = base(inputs) + 2 * (inputs @ layer.lora_A.T @ layer.lora_B.T)
        torch.testing.assert_close(layer(inputs), expected)
        self.assertFalse(base.weight.requires_grad)

    def test_real_encoders_only_update_the_selected_parameters(self):
        for kind in ('xlsr', 'bert'):
            for mode, indices in [('first_half', [0, 1]), ('last_half', [2, 3]),
                                  ('last_layer', [3]), ('frozen', []), ('lora', [])]:
                with self.subTest(kind=kind, mode=mode):
                    torch.manual_seed(7); model = make_tiny_model(kind, mode); model.train()
                    before = {n: p.detach().clone() for n, p in model.named_parameters()}
                    buffers = {n: p.detach().clone() for n, p in model.ssl_encoder.named_buffers()}
                    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=.1)
                    loss = nn.functional.cross_entropy(model(tiny_inputs(kind)), torch.tensor([0, 1]))
                    loss.backward()
                    self.assertTrue(torch.isfinite(loss))
                    self.assertTrue(all(p.requires_grad for p in model.bridge.parameters()))
                    self.assertTrue(all(p.requires_grad for p in model.aasist.parameters()))
                    for n, p in model.named_parameters():
                        if not p.requires_grad:self.assertIsNone(p.grad, n)
                    if mode == 'lora':
                        self.assertEqual(len(model.ssl_training_summary['lora_projections']), 8)
                        for n, p in model.ssl_encoder.named_parameters():
                            self.assertEqual(p.requires_grad, n.endswith(('lora_A', 'lora_B')), n)
                    else:
                        self.assertEqual(model.ssl_training_summary['trainable_encoder_layer_indices_zero_based'], indices)
                        for index, block in enumerate(model.ssl_encoder.model.encoder.layers):
                            self.assertTrue(all(p.requires_grad == (index in indices) for p in block.parameters()))
                            if index in indices:self.assertTrue(any(p.grad is not None and torch.any(p.grad != 0) for p in block.parameters()))
                    optimizer.step()
                    if mode in ('frozen', 'lora'):
                        for n, p in model.ssl_encoder.named_buffers():
                            self.assertTrue(torch.equal(buffers[n], p), n)
                    changed = []
                    for n, p in model.named_parameters():
                        if not p.requires_grad:self.assertTrue(torch.equal(before[n], p.detach()), n)
                        elif not torch.equal(before[n], p.detach()):changed.append(n)
                    self.assertTrue(any(n.startswith('bridge.') for n in changed))
                    if mode != 'frozen':self.assertTrue(any(n.startswith('ssl_encoder.') for n in changed))

    def test_lora_full_state_round_trip_supports_evaluation(self):
        for kind in ('xlsr', 'bert'):
            torch.manual_seed(9); model = make_tiny_model(kind, 'lora')
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if n.endswith('lora_B'):p.normal_(0., .01)
            state = copy.deepcopy(model.state_dict()); other = make_tiny_model(kind, 'lora'); other.load_state_dict(state)
            model.eval(); other.eval(); inputs = tiny_inputs(kind)
            torch.testing.assert_close(model(inputs), other(inputs), rtol=0, atol=0)


if __name__ == '__main__':unittest.main()
