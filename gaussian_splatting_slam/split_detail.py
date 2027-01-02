"""Select missing multiview texture at the current maintenance pass."""

import torch

from .color_solve import _render
from .spatial_texture import bake_texture
from .tracking_loss import apply_exposure
from .tracking_raster import _project_tiles, mapping_rgb


def _detail_vote(model, camera, sample, near_plane):
    import _splatslam_rgbd as cuda

    projection = _project_tiles(model, camera, near_plane)
    if projection[2] is None:
        return model.means.new_zeros(len(model.means))
    rgb = mapping_rgb(model, camera.camera_to_worlds[0, :3, 3])
    args, image, alpha = _render(projection, model.opacities.sigmoid(), rgb)
    target = torch.cat((sample["image"].float() / 255, sample["depth_image"]), -1)
    image[..., :3] = apply_exposure(image[..., :3], sample.get("exposure")).clamp(0, 1)
    obs = cuda.detail_pixels(target, image, alpha)
    # Reuse the front-to-back CUDA traversal with per-contributor depth
    # rejection. Vote only for visible splats that miss actual texture.
    gap, error, _, weight = cuda.color_equations(*args, obs, alpha).unbind(1)
    denom = weight.clamp_min(0.25)
    return (gap / denom).clamp_max(0.2) * (error / denom / 0.04).clamp_max(1)


class SplitDetail:
    def __init__(self, modes, near_plane):
        self.modes = modes
        self.near_plane = near_plane
        self.views = ()
        self.priority = None

    @torch.no_grad()
    def prepare(self, model, window, stats):
        self.stats = stats
        # Re-render current geometry at most once per distinct camera. The
        # second strongest vote rejects isolated errors or repeated replays.
        unique = {sample["frame_index"]: (view, sample) for view, sample in window}
        self.views = list(unique.values())[-4:]
        self.priority = None
        if "frequency-split" in self.modes and len(self.views) >= 2:
            votes = [_detail_vote(model, v, s, self.near_plane) for v, s in self.views]
            self.priority = torch.stack(votes).topk(2, dim=0).values[1]
            stats["frequency_candidates"] = int((self.priority >= 0.01).sum())

    def adjust(self, score, initial):
        if initial or self.priority is None:
            return score
        priority, self.priority = self.priority, None
        # A 1% missing contrast in two views can promote a weak gradient
        # to the native split threshold, while retaining geometry updates.
        return score + 0.02 * priority

    def color_children(self, extra, split, model):
        if len(self.views) < 2:
            return
        if "contrast-children" in self.modes:
            self.stats["contrast_pairs"] = bake_texture(
                extra, split, model, self.views, direct=True
            )
        if "spatial-texture" in self.modes:
            self.stats["texture_pairs"] = bake_texture(extra, split, model, self.views)
