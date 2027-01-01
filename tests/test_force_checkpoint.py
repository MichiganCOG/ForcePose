import unittest

import torch
from torch import nn

from common.utils import load_force_weights


class ForceCheckpointTest(unittest.TestCase):
    def test_wrapped_and_plain_checkpoints(self):
        for save_wrapped in (False, True):
            for load_wrapped in (False, True):
                with self.subTest(save_wrapped=save_wrapped, load_wrapped=load_wrapped):
                    source = nn.Linear(3, 6)
                    target = nn.Linear(3, 6)
                    weights = (nn.DataParallel(source) if save_wrapped else source).state_dict()
                    load_force_weights(nn.DataParallel(target) if load_wrapped else target, weights)
                    for expected, actual in zip(source.parameters(), target.parameters()):
                        self.assertTrue(torch.equal(expected, actual))
                    self.assertEqual('module.weight' in weights, save_wrapped)

    def test_partial_weights_only_for_finetuning(self):
        model = nn.Linear(3, 6)
        partial = {'module.weight': torch.ones_like(model.weight)}
        with self.assertRaisesRegex(RuntimeError, 'bias'):
            load_force_weights(model, partial, evaluate=True)
        model = nn.Linear(3, 6)
        original_bias = model.bias.detach().clone()
        load_force_weights(model, partial)
        self.assertTrue(torch.equal(model.weight, partial['module.weight']))
        self.assertTrue(torch.equal(model.bias, original_bias))

    def test_evaluation_accepts_legacy_extras_and_unused_pose_head(self):
        model = nn.Module()
        model.head = nn.Linear(3, 51)
        model.head_grf = nn.Linear(3, 6)
        weights = {'head_grf.' + k: v for k, v in model.head_grf.state_dict().items()}
        weights['obsolete'] = torch.zeros(1)
        load_force_weights(model, weights, evaluate=True)
        model.multitask = True
        with self.assertRaisesRegex(RuntimeError, 'head.weight'):
            load_force_weights(model, weights, evaluate=True)

    def test_finetuning_rejects_unrelated_weights(self):
        with self.assertRaisesRegex(RuntimeError, 'No matching'):
            load_force_weights(nn.Linear(3, 6), {'other': torch.ones(1)})
