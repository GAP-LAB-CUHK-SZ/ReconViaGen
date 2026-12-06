"""Rematch state propagation, interrupted resume, and fallback on CPU."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from conghui.pipeline.refinement import reprojection, schedule


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.initial = np.eye(4)
        self.data = SimpleNamespace(object_id='fixture', frames=[])
        self.matched = dict(points=[dict(frame_id=i) for i in (7, 9) for _ in range(3)],
                            mask_policy=dict(mode='dilated'))
        self.calls = []

    def fit(self, start, reference, groups, config):
        self.assertTrue(np.array_equal(reference, self.initial))
        self.assertEqual(config['steps'], 4)
        result = start.copy()
        result[0, 3] += .01
        return dict(T=result.tolist(), updates=4, status='complete', points=6)

    def match(self, transform, output):
        self.calls.append((transform.copy(), output))
        return self.matched

    def run_branch(self, **kwargs):
        options = dict(total_steps=12, block_steps=4, config=dict(steps=4),
                       matcher=self.match, fit_block=self.fit)
        options.update(kwargs)
        with patch.object(reprojection, 'prepare', return_value=[dict(xyz=np.zeros((6, 3)))]):
            return schedule.run_rematched(self.data, self.initial, [7, 9], self.root,
                                          'bounded', **options)

    def test_interrupted_resume_continues_with_previous_pose_and_original_reference(self):
        def interrupted(transform, output):
            if output.parent.name == 'round_004':
                raise RuntimeError('interrupted')
            return self.match(transform, output)
        with self.assertRaisesRegex(RuntimeError, 'interrupted'):
            self.run_branch(matcher=interrupted)
        first = self.root / 'bounded/round_000/fit.json'
        before = first.read_bytes()
        self.calls.clear()
        result = self.run_branch()
        self.assertEqual([p.parent.name for _, p in self.calls], ['round_004', 'round_008'])
        np.testing.assert_allclose([t[0, 3] for t, _ in self.calls], [.01, .02])
        self.assertEqual(first.read_bytes(), before)
        self.assertEqual(result['optimizer_updates'], 12)
        self.assertEqual(result['rematch_steps'], [0, 4, 8])
        np.testing.assert_allclose(result['T'][0][3], .03)
        source = json.loads((self.root / 'bounded/round_008/source.json').read_text())
        self.assertEqual(source['training_frame_ids'], [7, 9])
        self.assertEqual(source['reference_initial_transform'], self.initial.tolist())

    def test_insufficient_matches_keeps_last_pose_and_stops(self):
        def match(transform, output):
            if output.parent.name == 'round_004':
                return dict(points=[], mask_policy=dict(mode='dilated'))
            return self.match(transform, output)
        fitter = Mock(side_effect=self.fit)
        result = self.run_branch(matcher=match, fit_block=fitter)
        self.assertEqual(fitter.call_count, 1)
        self.assertEqual(result['status'], 'partial')
        self.assertEqual(result['optimizer_updates'], 4)
        self.assertEqual(result['rematch_steps'], [0, 4])
        np.testing.assert_allclose(result['T'][0][3], .01)
        self.assertFalse((self.root / 'bounded/round_008').exists())

    def test_invalid_schedule_fails_before_matching_or_writing(self):
        match = Mock(side_effect=AssertionError('must not match'))
        for changes in (dict(total_steps=0), dict(block_steps=0), dict(total_steps=10),
                        dict(config=dict(steps=3))):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.run_branch(matcher=match, **changes)
        self.assertFalse(list(self.root.iterdir()))


if __name__ == '__main__':
    unittest.main()
