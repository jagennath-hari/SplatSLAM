"""Online sampling limits and bounded RGB-D replay selection."""

import math
import random

import torch


class SamplingFloor:
    """Remember the finest supported pixel pitch per Gaussian in log metres."""

    def __init__(self, points):
        self.minimum = points.new_full((len(points), 1), torch.inf)

    def resize(self, keep, count, parents):
        children = (
            self.minimum[parents]
            if parents is not None
            else self.minimum.new_full((count, 1), torch.inf)
        )
        self.minimum = torch.cat((self.minimum[keep], children))

    @torch.no_grad()
    def apply(self, model, camera, supported):
        center = camera.camera_to_worlds[0, :3, 3]
        focal = torch.maximum(camera.fx.flatten()[0], camera.fy.flatten()[0])
        distance = (model.means - center).norm(dim=1, keepdim=True)
        pitch = (math.sqrt(0.1) * distance / focal).log()
        valid = supported[:, None] & torch.isfinite(pitch)
        self.minimum = torch.where(valid, torch.minimum(self.minimum, pitch), self.minimum)

        # Bake only the missing width into the map. Repeated observations cannot
        # convolve the same kernel again. Tracking and exports see identical rows.
        floor = torch.where(torch.isfinite(self.minimum), self.minimum, -torch.inf)
        filtered = torch.maximum(model.scales, floor)
        log_ratio = (model.scales - filtered).sum(dim=1, keepdim=True)
        # Preserve integrated 3D density in the Gaussian approximation.
        for logits in (model.opacities, getattr(model, "geometry_logits", None)):
            if logits is not None:
                adjusted = torch.logit(logits.sigmoid() * log_ratio.exp(), eps=1e-7)
                logits.copy_(torch.where(log_ratio < 0, adjusted, logits))
        model.scales.copy_(filtered)
        return int((log_ratio < 0).sum())


class ReplayPolicy:
    """Spend one history slot on persistent errors and one on uniform exploration."""

    def __init__(self):
        self.scores = {}
        self.pairs = 0

    def record(self, ids, losses, step):
        # Copy the scalar scores together after the joint update. Never retain
        # a render graph, image or device tensor in the history index.
        for index, loss in zip(ids, torch.stack(losses).tolist()):
            previous, _ = self.scores.get(index, (loss, step))
            self.scores[index] = (0.75 * previous + 0.25 * loss, step)

    def select(self, history, step):
        pool = random.sample(history, min(8, len(history)))
        if len(pool) <= 2:
            return pool

        def priority(pair):
            error, last = self.scores.get(pair[1]["frame_index"], (0.05, 0))
            # Limit the influence of irreconcilable observations. Penalize
            # immediately repeated views while giving stale views another turn.
            age = min(max(step - last, 0), 32)
            return (0.01 + min(error, 0.15)) * (0.2 + age / 32)

        self.pairs += 1
        best = max(range(len(pool)), key=lambda i: priority(pool[i]))
        return [pool.pop(best), pool[0]]
