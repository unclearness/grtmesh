# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Panoptic re-export tests. Run in the project's Python environment."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import panoptic_prepare as prepare
from panoptic_meta import accepted_kinects, find_paths_in_frame, require_accepted


class ReexportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.seq = Path(tmp.name) / "sample"
        self.out = Path(tmp.name) / "out"
        self.frame = self.out / "frames/hd_00000000"
        self.rgb = self.frame / "k01_rgb.jpg"
        self.depth = self.frame / "k01_depth.png"
        self.gt = self.frame / "k01_rgb.jpg.undist.jpg"
        self.source = self.seq / "kinectImgs/50_01/50_01_00000001.jpg"
        self.source.parent.mkdir(parents=True)
        self.assertTrue(cv2.imwrite(str(self.source), np.full((8, 8, 3), 32, np.uint8)))
        data = self.seq / "kinect_shared_depth/KINECTNODE1/depthdata.dat"
        data.parent.mkdir(parents=True)
        np.ones((424, 512), np.uint16).tofile(data)
        clock = {"KINECTNODE1": {"univ_time": [0, 33, 66]}}
        (self.seq / "ksynctables_sample.json").write_text(
            json.dumps({"kinect": {"color": clock, "depth": clock}}))
        camera = {"K_color": np.eye(3).tolist(), "distCoeffs_color": [0] * 5}
        (self.seq / "kcalibration_sample.json").write_text(
            json.dumps({"sensors": [camera]}))
        self.export(0)
        self.assertEqual(accepted_kinects(self.frame), {1})
        prepare.undistort_ground_truth(self.out, [1], 0, 1, False)
        self.assertTrue(self.gt.exists())

    def export(self, time):
        (self.seq / "synctables_sample.json").write_text(
            json.dumps({"hd": {"univ_time": [time]}}))
        prepare.export_rgbd(self.seq, self.out, [1], 0, 1)

    def assert_invalidated(self):
        for p in (self.rgb, self.depth, self.gt):
            self.assertFalse(p.exists(), p)
        with self.assertRaises(FileNotFoundError):
            require_accepted(self.frame, 1)

    def test_time_rejection_and_recovery(self):
        self.export(200)
        self.assert_invalidated()
        # A stale raw file left by an older exporter must not generate GT.
        self.rgb.write_bytes(self.source.read_bytes())
        prepare.undistort_ground_truth(self.out, [1], 0, 1, True)
        self.assertFalse(self.gt.exists())
        self.export(0)
        require_accepted(self.frame, 1)
        self.assertTrue(self.depth.exists())

    def test_shorter_reextraction_drops_only_the_old_tail(self):
        video = self.seq / "kinectVideos/kinect_50_01.mp4"
        video.parent.mkdir()
        video.touch()
        tail = self.source.with_name("50_01_00000002.jpg")
        unrelated = self.source.with_name("preview.jpg")
        tail.touch()
        unrelated.touch()

        def extract(cmd, check):
            Path(cmd[-1] % 1).write_bytes(b"new frame")

        with mock.patch.object(prepare.subprocess, "run", side_effect=extract):
            prepare.extract_kinect_images(self.seq, [1], overwrite=True)
        self.assertEqual(self.source.read_bytes(), b"new frame")
        self.assertFalse(tail.exists())
        self.assertTrue(unrelated.exists())

    def test_valid_replacement_invalidates_cached_ground_truth(self):
        self.export(0)
        self.assertFalse(self.gt.exists())
        self.assertTrue(self.rgb.exists() and self.depth.exists())

    def test_missing_sync_and_missing_source(self):
        self.source.unlink()
        self.export(0)
        self.assert_invalidated()
        prepare.export_rgbd(self.seq, self.out, [2], 0, 1)
        self.assertEqual(accepted_kinects(self.frame), set())

    def test_failed_second_write(self):
        write = cv2.imwrite
        with mock.patch.object(cv2, "imwrite", side_effect=lambda path, image:
                               False if path.endswith(".png") else write(path, image)):
            with self.assertRaises(OSError):
                self.export(0)
        self.assert_invalidated()
        self.assertFalse(list(self.frame.glob("*.tmp.*")))

    def test_baseline_never_substitutes_gt_or_staging_images(self):
        self.assertEqual(find_paths_in_frame(self.frame, 1), (self.rgb, self.depth))
        self.rgb.rename(self.frame / "k01_rgb.tmp.jpg")
        for legacy in (False, True):
            if legacy:
                (self.frame / "meta.json").unlink()
            with self.assertRaises(FileNotFoundError):
                find_paths_in_frame(self.frame, 1)
        alternate = self.frame / "k01_rgb.png"
        self.assertTrue(cv2.imwrite(str(alternate), cv2.imread(str(self.source))))
        self.assertEqual(find_paths_in_frame(self.frame, 1), (alternate, self.depth))

    def test_legacy_and_duplicate_records(self):
        path = self.frame / "meta.json"
        path.unlink()
        require_accepted(self.frame, 1)
        pick = {"kinect_id": 1, "ok": True}
        path.write_text(json.dumps({"picks": [pick, pick]}))
        with self.assertRaises(ValueError):
            accepted_kinects(self.frame)


if __name__ == "__main__":
    unittest.main()
