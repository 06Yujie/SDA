from collections import OrderedDict
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from sda.data.io import write_jsonl
from sda.models.lora import inject_lora_by_tower, lora_state_dict
from sda.training.checkpoint import load_checkpoint, save_checkpoint
from sda.training.engine import evaluate_loss
from sda.training.train import main


class TinyEncoders(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = nn.Sequential(OrderedDict([
            ('c_fc', nn.Linear(12, 8)), ('c_proj', nn.Linear(8, 8))]))
        self.transformer = nn.Sequential(OrderedDict([
            ('c_fc', nn.Linear(8, 8)), ('c_proj', nn.Linear(8, 8))]))

    def encode_image(self, x, normalize=True):
        return F.normalize(self.visual(x.flatten(1)), dim=-1)

    def encode_text(self, tokens, normalize=True):
        return F.normalize(self.transformer(tokens.float()), dim=-1)


def preprocess(image):
    return torch.from_numpy(np.array(image).copy()).float().flatten() / 255


def tokenize(captions):
    return torch.tensor([[ord(c[i % len(c)]) / 128 for i in range(8)] for c in captions])


class TrainingTests(unittest.TestCase):
    def build(self):
        model = TinyEncoders().requires_grad_(False)
        adapters = inject_lora_by_tower(model, dropout=.5)
        return model, adapters

    def test_checkpoint_roundtrip_and_legacy_scalars(self):
        model, _ = self.build()
        log_alpha, beta = nn.Parameter(torch.tensor(1.)), nn.Parameter(torch.tensor(-2.))
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'adapter.pt'
            args = SimpleNamespace(model='tiny-SigLIP', pretrained='test', loss_type='siglip')
            save_checkpoint(model, log_alpha, beta, args, path)
            with torch.no_grad():
                log_alpha.fill_(0)
            load_checkpoint(model, log_alpha, beta, path)
            self.assertEqual(log_alpha.item(), 1)
            legacy = {'lora': lora_state_dict(model), 'logit_scale': torch.tensor(3.),
                      'logit_bias': torch.tensor(-4.)}
            torch.save(legacy, path)
            load_checkpoint(model, log_alpha, beta, path)
            self.assertEqual((log_alpha.item(), beta.item()), (3, -4))

    def test_evaluation_disables_dropout_and_restores_mode(self):
        model, _ = self.build()
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if 'lora_B' in name:
                    parameter.normal_()
        args = SimpleNamespace(lambda_dir=1., lambda_margin=.5, m=.2, loss_type='siglip')
        batch = {'x0': torch.rand(2, 12), 'x1': torch.rand(2, 12),
                 'tokens0': torch.rand(2, 8), 'tokens1': torch.rand(2, 8)}
        values = (model, [batch], 'cpu', None, torch.tensor(0.), torch.tensor(-1.), args)
        model.train()
        first = evaluate_loss(*values)
        self.assertTrue(model.training)
        self.assertEqual(first, evaluate_loss(*values))
        model.eval()
        evaluate_loss(*values)
        self.assertFalse(model.training)

    def test_one_epoch_with_real_loaders_and_checkpoints(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            split_paths = []
            for split, count in [('train', 4), ('val', 2), ('test', 2)]:
                rows = []
                for i in range(count):
                    paths = []
                    for variant in (0, 1):
                        path = directory / f'{split}_{i}_{variant}.png'
                        Image.new('RGB', (2, 2), (20 + i * 20, 40 + variant * 80, 50)).save(path)
                        paths.append(str(path))
                    rows.append({'id': f'{split}_{i}', 'image_id': f'{split}_{i}',
                                 'image': paths[0], 'edit_image': paths[1],
                                 'orig_caption': 'a red object', 'new_caption': 'a blue object'})
                path = directory / f'{split}.jsonl'
                write_jsonl(path, rows)
                split_paths.append(path)
            model, adapters = self.build()
            frozen_before = {n: p.detach().clone() for n, p in model.named_parameters()
                             if not p.requires_grad}
            output = directory / 'outputs'
            argv = ['--train-jsonl', str(split_paths[0]), '--val-jsonl', str(split_paths[1]),
                    '--test-jsonl', str(split_paths[2]), '--model', 'tiny-SigLIP',
                    '--pretrained', 'test', '--out', str(output), '--epochs', '1',
                    '--batch-size', '2', '--num-workers', '0', '--amp', 'no',
                    '--warmup', '0', '--lr', '.01']
            with patch('sda.training.train.build_encoders', return_value=(model, preprocess, tokenize, adapters)), \
                 patch('sda.training.train.plot_loss_curve'), redirect_stdout(io.StringIO()):
                self.assertEqual(main(argv), 0)
            for name, before in frozen_before.items():
                torch.testing.assert_close(dict(model.named_parameters())[name], before)
            for filename in ['lora_best.pt', 'lora_final.pt', 'test_metrics.json',
                             'train_step_history.csv', 'epoch_history.csv', 'config.json']:
                self.assertTrue((output / filename).is_file(), filename)
            self.assertIn('tuned_best', json.loads((output / 'test_metrics.json').read_text()))
            self.assertTrue(any(p.abs().sum() > 0 for n, p in model.named_parameters()
                                if 'lora_B' in n))


if __name__ == '__main__':
    unittest.main()
