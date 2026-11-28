import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image
import torch

from sda.data.dataset import VariantGroupDataset
from sda.data.filter import inspect_pair_four_way
from sda.data.images import aligned_size, image_difference_metrics
from sda.data.io import read_jsonl, write_jsonl
from sda.data.splits import group_split_rows, row_group_id, validate_explicit_splits
from sda.data.validation import validate_rewrite


class DataTests(unittest.TestCase):
    def test_rewrite_preserves_unchanged_text(self):
        c0 = 'A white cat sits on a chair.'
        result = {'original_word': 'white', 'new_word': 'black',
                  'new_caption': 'A black cat sits on a chair.'}
        self.assertTrue(validate_rewrite(c0, result)[0])
        result['new_caption'] = 'A black cat sits on a sofa.'
        self.assertFalse(validate_rewrite(c0, result)[0])

    def test_splits_are_disjoint_and_reproducible(self):
        rows = [{'id': str(i), 'image_id': i // 3} for i in range(36)]
        first = group_split_rows(rows, .15, .15, 7)
        self.assertEqual(first, group_split_rows(rows, .15, .15, 7))
        self.assertEqual(sum(map(len, first[:3])), len(rows))
        train, val, test = first[3:]
        self.assertFalse(train & val or train & test or val & test)
        self.assertEqual(row_group_id({'image_id': 0, 'image': 'zero.jpg'}), 0)
        with self.assertRaises(RuntimeError):
            validate_explicit_splits(rows[:3], rows[2:6], [])

    def test_image_prefilter(self):
        black = Image.new('RGB', (32, 48))
        white = Image.new('RGB', (32, 48), 'white')
        self.assertEqual(aligned_size(640, 426, 1024), (640, 432))
        same = image_difference_metrics(black, black, 32, 48, 20, 2)
        changed = image_difference_metrics(black, white, 32, 48, 20, 2)
        self.assertEqual(same['difference_mae'], 0)
        self.assertEqual(changed['difference_mae'], 255)
        self.assertEqual(changed['changed_pixel_fraction'], 1)

    def test_dataset_and_manifest_compatibility(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            Image.new('RGB', (2, 2), 'red').save(directory / 'x0.png')
            Image.new('RGB', (2, 2), 'blue').save(directory / 'x1.png')
            rows = [{'image': 'x0.png', 'edit_image': 'x1.png',
                     'orig_caption': 'red', 'new_caption': 'blue'}]
            manifest = directory / 'groups.jsonl'
            write_jsonl(manifest, rows)
            self.assertEqual(list(read_jsonl(manifest)), rows)
            preprocess = lambda image: torch.tensor(np.array(image)).permute(2, 0, 1)
            tokenizer = lambda captions: torch.tensor([[len(c)] for c in captions])
            data = VariantGroupDataset(manifest, preprocess, tokenizer, str(directory))
            batch = data.collate([data[0]])
            self.assertEqual(tuple(batch['x0'].shape), (1, 3, 2, 2))
            self.assertEqual(batch['tokens1'].item(), 4)

    def test_four_way_inspection_without_network(self):
        captured = {}
        verdict = {'accept': True, 'score': 5, 'reason': 'Consistent edit.',
                   'caption_a_matches_image_a': True, 'caption_b_matches_image_b': True,
                   'caption_a_matches_image_b': False, 'caption_b_matches_image_a': False}
        def create(**kwargs):
            captured.update(kwargs)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                content=json.dumps(verdict)))])
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        result = inspect_pair_four_way(client, 'test-model', {}, 'data:original', 'data:edited')
        self.assertEqual(result, verdict)
        self.assertEqual(captured['temperature'], 0)
        self.assertEqual(captured['messages'][1]['content'][2]['image_url']['url'], 'data:original')
        self.assertEqual(captured['messages'][1]['content'][4]['image_url']['url'], 'data:edited')


if __name__ == '__main__':
    unittest.main()
