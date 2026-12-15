"""Compact current-frame RGB hand foreground predictor."""

import torch
from torch import nn
from torch.nn import functional as F

SIZE = (224, 128)


def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.SiLU(),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.SiLU())


class Presence(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = block(3, 12)
        self.middle = block(12, 20)
        self.deep = block(20, 32)
        self.join = block(52, 20)
        self.output = nn.Sequential(block(32, 12), nn.Conv2d(12, 1, 1))

    def forward(self, rgb):
        local = self.local(rgb)
        mid = self.middle(F.max_pool2d(local, 2))
        deep = self.deep(F.max_pool2d(mid, 2))
        up = self.join(torch.cat((F.interpolate(deep, size=mid.shape[-2:]), mid), dim=1))
        return self.output(torch.cat((F.interpolate(up, size=local.shape[-2:]), local), dim=1))[:, 0]


@torch.inference_mode()
def detect(model, threshold, rgb):
    """Return full-image rectangles and masks from a single camera exposure."""
    import cv2
    import numpy as np

    frame = cv2.resize(rgb, SIZE, interpolation=cv2.INTER_AREA)
    x = torch.from_numpy(np.ascontiguousarray(frame.transpose(2, 0, 1))).to(
        dtype=torch.float32, device=next(model.parameters()).device)
    probability = model(x[None] / 255)[0].sigmoid().cpu().numpy()
    binary = probability >= threshold
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype("u1"), 8)
    width, height = rgb.shape[1], rgb.shape[0]
    components = sorted(range(1, n), key=lambda i: -stats[i, cv2.CC_STAT_AREA])
    boxes, shapes = [], []
    for i in components:
        if stats[i, cv2.CC_STAT_AREA] < 10:
            break
        x0, y0, w, h = stats[i, :4]
        lo = np.floor(np.array([x0, y0])*[width/SIZE[0], height/SIZE[1]]).astype(int)
        hi = np.ceil((np.array([x0+w, y0+h]))*[width/SIZE[0], height/SIZE[1]]).astype(int)
        boxes.append(np.r_[lo, hi-lo].tolist())
        shapes.append(cv2.resize((labels == i).astype("u1"), (width, height),
                                 interpolation=cv2.INTER_NEAREST))
    return boxes, shapes
