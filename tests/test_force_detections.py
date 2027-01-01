import unittest

import numpy as np

from data.prepare_data_force_pose import aligned_detections


def detection(x):
    return {'keypoints': [x, 2, 0.9] * 17}


class DetectionAlignmentTests(unittest.TestCase):
    def test_missing_key_and_empty_detections_keep_their_frames(self):
        frames = [{'a': detection(i), 'b': detection(i + 10)} for i in range(6)]
        del frames[1]['b']
        frames[2]['b'] = {}
        frames[3]['b'] = {}
        poses, window = aligned_detections(frames, ['a', 'absent', 'b'])
        self.assertEqual(window, slice(0, 6))
        self.assertEqual(len(poses), 2)
        self.assertEqual(poses[1].shape, (6, 17, 2))
        np.testing.assert_array_equal(poses[0][:, 0, 0], np.arange(6))
        np.testing.assert_array_equal(poses[1][:, 0, 0], [10, 10, 10, 10, 14, 15])

    def test_clip_leading_misses_and_shorter_tail_together(self):
        frames = [{'a': detection(i), 'b': detection(i + 10)} for i in range(5)]
        frames[0]['a'] = {}
        del frames[-1]['b']
        poses, window = aligned_detections(frames, ['a', 'b'])
        np.testing.assert_array_equal(np.arange(5)[window], [1, 2, 3])
        np.testing.assert_array_equal(poses[0][:, 0, 0], [1, 2, 3])
        np.testing.assert_array_equal(poses[1][:, 0, 0], [11, 12, 13])

    def test_no_usable_window(self):
        with self.assertRaisesRegex(ValueError, 'camera_b'):
            aligned_detections([{'camera_b': {}}], ['camera_b'])
        with self.assertRaisesRegex(ValueError, 'overlap'):
            aligned_detections([{'a': detection(1)}, {'b': detection(2)}], ['a', 'b'])
