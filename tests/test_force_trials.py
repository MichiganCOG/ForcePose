import csv
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from common.force_pose_dataset import camId2camName


class ForceTrialTest(unittest.TestCase):
    def test_shared_camera_keeps_all_subjects_and_repetitions(self):
        script = Path(__file__).resolve().parents[1] / 'run_poseformer_force.py'
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(tmp.name)

        config = Path('data/force_pose')
        config.mkdir(parents=True)
        view = next(iter(camId2camName))
        matrices = dict(r=np.eye(3).tolist(), t=[0, 0, 0])
        (config / '6_1_21.exconfig').write_text(json.dumps({'views': {view: {'matrices': matrices}}}))
        (config / 'FLIR_Intrinsics.inconfig').write_text('{}')

        # Every channel has the same waveform with a known error per trial.
        wave = np.tile([0, 2, 0, -2], 5).astype('float32')[:, None]
        xyz = np.zeros((len(wave), 17, 3), dtype='float32')
        samples, keypoints = {}, {}
        for subject, errors in [('Subject7', [1, 3]), ('Subject8', [8])]:
            samples[subject], keypoints[subject] = {}, {}
            for i, error in enumerate(errors):
                action = 'Squat ' + str(i)
                samples[subject][action] = dict(positions=xyz, positions_triangulated=xyz,
                                                forces=(wave + error).repeat(6, axis=1))
                keypoints[subject][action] = [xyz[..., :2].copy()]
        np.savez('data/data_3d_force_pose.npz', data=samples)
        metadata = dict(keypoints_symmetry=[[], []], num_joints=17)
        np.savez('data/data_2d_force_pose_pt_coco.npz', positions_2d=keypoints, metadata=metadata)

        class Predictor(torch.nn.Module):
            def forward(self, x):
                return torch.from_numpy(wave).unsqueeze(1).repeat(1, 1, 6)

        torch.save({'epoch': 0, 'model_pos': {}}, 'weights.bin')
        argv = [str(script), '--dataset', 'force_pose', '-k', 'pt_coco', '-ste', 'Subject7,Subject8',
                '--checkpoint', '.', '--evaluate', 'weights.bin', '-a', 'Squat']
        with patch.object(sys, 'argv', argv), patch('torch.cuda.is_available', return_value=False), \
                patch('common.model_poseformer.PoseTransformer', return_value=Predictor()):
            runpy.run_path(str(script), run_name='__main__')

        with open('errors_along_axes.txt') as f:
            headers, row = csv.reader(f)
        self.assertEqual(float(row[headers.index(camId2camName[view])]), 4.0)
        self.assertAlmostEqual(float(row[headers.index('Medio-Lateral (Fx)')]), 4.0 * 88.37, places=3)
        with open('peak_distance_avg.txt') as f:
            headers, row = csv.reader(f)
        self.assertAlmostEqual(float(row[headers.index('peak')]), 2 * 4.0 * 88.37, places=3)
