"""Regression checks for reusing RGB-D samples and Nerfstudio cameras."""

import unittest

import torch
from nerfstudio.cameras.cameras import Cameras

from gaussian_splatting_slam.tracking_raster import pinhole
from gaussian_splatting_slam.window_adjustment import LocalPose, _observation, rgbd_losses


class ViewCacheTests(unittest.TestCase):
    def setUp(self):
        self.view = Cameras(
            camera_to_worlds=torch.eye(4)[None, :3],
            fx=520.0,
            fy=530.0,
            cx=320.0,
            cy=240.0,
            width=640,
            height=480,
        )
        self.sample = {
            "image": torch.full((3, 4, 3), 255, dtype=torch.uint8),
            "depth_image": torch.ones(3, 4, 1),
        }

    def test_resize_and_pose_use_the_new_calibration(self):
        local = LocalPose(self.view, self.sample)
        old = pinhole(self.view)
        self.assertIs(pinhole(self.view), old)
        self.view.rescale_output_resolution(0.5)
        self.assertEqual(pinhole(self.view), (260, 265, 160, 120, 240, 320))
        self.assertEqual(tuple(local.intrinsics), (260, 265, 160, 120))

    def test_intrinsics_changed_in_place_and_by_replacement(self):
        pinhole(self.view)
        self.view.fx.add_(1)
        self.assertEqual(pinhole(self.view)[0], 521)
        self.view.cx = torch.full_like(self.view.cx, 300)
        self.assertEqual(pinhole(self.view)[2], 300)

    def test_refresh_rgb_and_lit_mask(self):
        old = _observation(self.sample)
        self.assertIs(_observation(self.sample), old)
        self.sample["image"][0].zero_()
        target, lit, _, _ = _observation(self.sample)
        self.assertFalse(lit[0].any())
        self.assertEqual(target[0].sum().item(), 0)
        self.sample["image"] = torch.full_like(self.sample["image"], 128)
        target, lit, _, _ = _observation(self.sample)
        self.assertTrue(lit.all())
        torch.testing.assert_close(target, torch.full_like(target, 128 / 255))

    def test_reject_replaced_or_edited_invalid_depth_and_recover(self):
        depth = self.sample["depth_image"]
        _observation(self.sample)
        self.sample["depth_image"] = torch.zeros_like(depth)
        with self.assertRaisesRegex(ValueError, "valid predicted depth"):
            _observation(self.sample)
        self.sample["depth_image"] = depth
        _observation(self.sample)
        depth.fill_(float("nan"))
        with self.assertRaisesRegex(ValueError, "valid predicted depth"):
            _observation(self.sample)
        depth[0].fill_(2)
        _, _, _, valid = _observation(self.sample)
        self.assertEqual(valid.sum().item(), 4)

    def test_inference_tensors_have_no_version_counter(self):
        with torch.inference_mode():
            self.sample["image"] = self.sample["image"].clone()
            _observation(self.sample)
            self.sample["image"].zero_()
        self.assertFalse(_observation(self.sample)[1].any())

    def test_reuse_matches_fresh_loss_and_gradients(self):
        def loss_and_grad(sample):
            rgb = torch.full((3, 4, 3), 0.3, requires_grad=True)
            z = torch.full((3, 4, 1), 0.7, requires_grad=True)
            losses = rgbd_losses(rgb, z, sample)
            return (*losses.values(), *torch.autograd.grad(sum(losses.values()), (rgb, z)))

        loss_and_grad(self.sample)
        self.sample["image"][:, 0].zero_()
        self.sample["depth_image"][0].zero_()
        fresh = {k: self.sample[k] for k in ("image", "depth_image")}
        torch.testing.assert_close(loss_and_grad(self.sample), loss_and_grad(fresh), atol=0, rtol=0)
