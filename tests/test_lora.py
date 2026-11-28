import copy
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from sda.models.lora import LoRALinear, LoRAMultiheadAttention, inject_lora_by_tower


class LoRATests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)

    def adapter(self, base, dropout=.5):
        layer = LoRALinear(base, r=2, alpha=4, dropout=dropout)
        with torch.no_grad():
            layer.lora_B.normal_()
        return layer

    def test_linear_dropout_on_update_only(self):
        layer = self.adapter(nn.Linear(6, 4))
        x = torch.randn(3, 6)
        torch.manual_seed(10)
        expected = layer.base(x) + layer.scaling * F.linear(
            F.linear(F.dropout(x, .5, True), layer.lora_A), layer.lora_B)
        torch.manual_seed(10)
        torch.testing.assert_close(layer(x), expected)
        self.assertFalse(torch.equal(layer(x), layer(x)))
        layer.eval()
        torch.testing.assert_close(layer(x), F.linear(x, layer.weight, layer.bias))
        torch.testing.assert_close(layer(x), layer(x))

    def test_full_dropout_keeps_frozen_branch(self):
        layer = self.adapter(nn.Linear(6, 4), 1)
        x = torch.randn(3, 6)
        torch.testing.assert_close(layer(x), layer.base(x))
        layer(x).sum().backward()
        self.assertIsNone(layer.base.weight.grad)
        self.assertIsNotNone(layer.lora_B.grad)

    def test_zero_initialization_and_adapter_gradients(self):
        base = nn.Linear(6, 4)
        layer = LoRALinear(base, r=2)
        x = torch.randn(3, 6)
        torch.testing.assert_close(layer(x), base(x))
        layer(x).sum().backward()
        self.assertGreater(layer.lora_B.grad.abs().sum().item(), 0)
        self.assertIsNone(base.weight.grad)

    def test_attention_dropout_and_eval(self):
        for batch_first in (False, True):
            for need_weights in (False, True):
                with self.subTest(batch_first=batch_first, need_weights=need_weights):
                    base = nn.MultiheadAttention(8, 2, batch_first=batch_first)
                    reference = copy.deepcopy(base)
                    layer = LoRAMultiheadAttention(base, 2, 4, .5)
                    with torch.no_grad():
                        layer.out_proj.lora_B.normal_()
                    x = torch.randn((2, 5, 8) if batch_first else (5, 2, 8))
                    y1 = layer(x, x, x, need_weights=need_weights)[0]
                    y2 = layer(x, x, x, need_weights=need_weights)[0]
                    self.assertFalse(torch.equal(y1, y2))
                    y1.square().mean().backward()
                    self.assertGreater(layer.out_proj.lora_A.grad.abs().sum().item(), 0)
                    self.assertGreater(layer.out_proj.lora_B.grad.abs().sum().item(), 0)
                    self.assertIsNone(base.in_proj_weight.grad)
                    layer.eval()
                    with torch.no_grad():
                        reference.out_proj.weight.copy_(layer.out_proj.weight)
                    reference.eval()
                    expected = reference(x, x, x, need_weights=need_weights)[0]
                    torch.testing.assert_close(layer(x, x, x, need_weights=need_weights)[0],
                                               expected, atol=2e-6, rtol=2e-5)

    def test_attention_masks(self):
        base = nn.MultiheadAttention(8, 2, batch_first=True)
        layer = LoRAMultiheadAttention(copy.deepcopy(base), 2, 4, 0)
        x = torch.randn(2, 5, 8)
        for kind in ('boolean', 'float', 'three_dimensional'):
            mask = torch.ones(5, 5, dtype=torch.bool).triu(1)
            if kind == 'float':
                mask = torch.zeros(5, 5).masked_fill(mask, float('-inf'))
            if kind == 'three_dimensional':
                mask = mask.expand(4, -1, -1)
            padding = torch.zeros(2, 5, dtype=torch.bool)
            padding[0, -1] = True
            if kind == 'float':
                padding = torch.zeros(2, 5).masked_fill(padding, float('-inf'))
            expected = base(x, x, x, attn_mask=mask, key_padding_mask=padding,
                            need_weights=False)[0]
            actual = layer(x, x, x, attn_mask=mask, key_padding_mask=padding,
                           need_weights=False)[0]
            torch.testing.assert_close(actual, expected)

    def test_cross_attention_and_unbatched(self):
        for batched in (False, True):
            for separate in (False, True):
                base = nn.MultiheadAttention(8, 2, kdim=6 if separate else 8,
                                             vdim=4 if separate else 8)
                layer = LoRAMultiheadAttention(copy.deepcopy(base), 2, 4, 1)
                query = torch.randn((3, 2, 8) if batched else (3, 8))
                key = torch.randn((5, 2, base.kdim) if batched else (5, base.kdim))
                value = torch.randn((5, 2, base.vdim) if batched else (5, base.vdim))
                actual, weights = layer(query, key, value)
                expected, expected_weights = base(query, key, value)
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(weights, expected_weights)

    def test_both_towers_are_adapted(self):
        model = nn.Module()
        model.visual = nn.Module()
        model.visual.mlp = nn.Module()
        model.visual.mlp.fc1 = nn.Linear(8, 8)
        model.visual.mlp.fc2 = nn.Linear(8, 8)
        model.visual.attn = nn.Module()
        model.visual.attn.proj = nn.Linear(8, 8)
        model.text = nn.Module()
        model.text.attn = nn.MultiheadAttention(8, 2)
        model.text.c_fc = nn.Linear(8, 8)
        model.requires_grad_(False)
        parameters = inject_lora_by_tower(model)
        self.assertEqual(len(parameters), 10)
        self.assertIsInstance(model.visual.attn.proj, LoRALinear)
        self.assertIsInstance(model.text.attn, LoRAMultiheadAttention)


if __name__ == '__main__':
    unittest.main()
