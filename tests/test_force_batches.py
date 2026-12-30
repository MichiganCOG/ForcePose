import unittest

import numpy as np

from common.generators import ChunkedGenerator


class ForceBatchTest(unittest.TestCase):
    def test_optional_camera_and_pose_inputs(self):
        frames = np.arange(5)
        poses = [np.broadcast_to(frames[:, None, None], (5, 17, 2))]
        forces = [np.broadcast_to(frames[:, None], (5, 6))]
        for cameras in (None, [np.zeros(9)]):
            for targets in (None, [np.zeros((5, 17, 3))]):
                with self.subTest(camera=cameras is not None, target=targets is not None):
                    generator = ChunkedGenerator(2, cameras, targets, poses, 2,
                                                 shuffle=False, forces=forces)
                    seen = []
                    for cam, xyz, xy, grf in generator.next_epoch():
                        self.assertEqual(cam is None, cameras is None)
                        self.assertEqual(xyz is None, targets is None)
                        np.testing.assert_array_equal(xy[..., 0, 0], grf[..., 0])
                        seen.extend(grf[..., 0].ravel())
                    self.assertEqual(seen, [0, 1, 2, 3, 4, 4])

    def test_pose_only_batches_keep_three_outputs(self):
        generator = ChunkedGenerator(2, None, None, [np.zeros((3, 17, 2))], 1)
        self.assertEqual(len(next(generator.next_epoch())), 3)
