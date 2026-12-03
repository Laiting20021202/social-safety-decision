"""Causal multimodal proposals for the seven right arm joints and one finger.

Both methods return eight displacements *from the measured pose*, at 0.1 s
intervals. A downstream planner owns endpoint, collision, speed and grip checks.
An absent tactile transducer is never interpreted as a measured pressure of zero.
"""
from pathlib import Path

import numpy as np
import torch
from torch import nn

HORIZON = 8
PERIOD = 0.1
GEOMETRY = (2, 4, 4, 4)
RGB = (2, 24, 32, 3)
PHASES = ("carry", "return")


def features(rgb, geometry, q, effort, phase, progress):
    q = np.asarray(q, dtype=np.float32)
    if q.shape != (8,) or not np.isfinite(q).all():
        raise ValueError("Eight finite measured joint positions required")
    if phase not in PHASES or not np.isfinite(progress) or not 0 <= progress <= 1:
        raise ValueError("Expected recognized motion phase and progress in [0,1]")
    e = np.full(8, np.nan, np.float32) if effort is None else np.asarray(effort, np.float32)
    if e.shape != (8,):
        raise ValueError("Invalid right effort axes")
    rgb_ok = rgb is not None
    if rgb_ok and (np.shape(rgb) != RGB or np.asarray(rgb).dtype != np.uint8):
        raise ValueError("Provide two 24x32 uint8 RGB frames or None")
    color = (np.asarray(rgb).transpose(0, 3, 1, 2) / 255 if rgb_ok
             else np.zeros((2, 3, 24, 32))).astype(np.float32)
    geo_ok = geometry is not None
    grid = np.zeros(GEOMETRY, np.float32) if not geo_ok else np.asarray(geometry, np.float32)
    if grid.shape != GEOMETRY or not np.isfinite(grid).all() or grid.min() < 0 or grid.max() > 1:
        raise ValueError("Invalid semantic occupancy fractions")
    # Raw q, effort, eight effort availability flags, RGB/grid availability and task state.
    state = np.r_[q, np.where(np.isfinite(e), e, 0), np.isfinite(e),
                  rgb_ok, geo_ok, phase == "carry", progress].astype(np.float32)
    return color, grid, state


class ActionChunkTransformer(nn.Module):
    """Small CVAE with action posterior, per-view spatial tokens and learned queries."""
    def __init__(self, width=48, latent=8):
        super().__init__()
        self.rgb_tower = nn.Sequential(nn.Conv2d(3, 16, 5, 2, 2), nn.GroupNorm(4, 16),
                nn.SiLU(), nn.Conv2d(16, width, 3, 2, 1), nn.SiLU(), nn.AdaptiveAvgPool2d((2, 3)))
        self.geo_tower = nn.Sequential(nn.Conv3d(2, width, 3, padding=1), nn.SiLU(), nn.AvgPool3d(2))
        self.state = nn.Linear(28, width)
        self.action = nn.Linear(8, width)
        self.posterior = nn.TransformerEncoder(nn.TransformerEncoderLayer(width, 4, 96, .05,
                                                    batch_first=True), 1)
        self.posterior_pos = nn.Parameter(torch.randn(HORIZON + 1, width)*.02)
        self.mu_logvar = nn.Linear(width, 2*latent)
        self.z = nn.Linear(latent, width)
        self.pos = nn.Parameter(torch.randn(22, width)*.02)
        self.context = nn.TransformerEncoder(nn.TransformerEncoderLayer(width, 4, 96, .05,
                                                  batch_first=True), 1)
        self.decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(width, 4, 96, .05,
                                               batch_first=True), 2)
        self.query = nn.Parameter(torch.randn(HORIZON, width)*.08)
        self.out = nn.Linear(width, 8)

    def forward(self, rgb, grid, state, target=None):
        b = len(state)
        s = self.state(state)
        if target is not None:
            seq = torch.cat([s.unsqueeze(1), self.action(target)], 1) + self.posterior_pos
            mu, lv = self.mu_logvar(self.posterior(seq)[:, 0]).chunk(2, -1)
            lv = torch.clamp(lv, -8, 5)
            latent = mu + torch.exp(.5*lv)*torch.randn_like(mu)
            kl = .5*(mu.square() + lv.exp() - 1 - lv).mean()
        else:
            latent = s.new_zeros(b, self.z.in_features)
            kl = s.new_zeros(())
        cameras = self.rgb_tower(rgb.flatten(0, 1)).flatten(2).transpose(1, 2).reshape(b, 12, -1)
        geometry = self.geo_tower(grid).flatten(2).transpose(1, 2)
        memory = self.context(torch.cat([s[:, None], self.z(latent)[:, None], cameras, geometry], 1) + self.pos)
        return self.out(self.decoder(self.query.expand(b, -1, -1), memory)), kl


def rbf_features(rgb, geo, state, progress):
    # Keep the original 17 Gaussian phase kernels, separated by carry/return.
    centers = np.linspace(0., 1., 17)
    kernel = np.exp(-.5*((progress[:, None] - centers)/(.071875))**2)
    kernel /= kernel.sum(1, keepdims=True)
    phase = state[:, 26:27]
    color = rgb.reshape(-1, 2, 3, 3, 8, 4, 8).mean((4, 6)).reshape(len(state), -1)
    sensing = np.concatenate([state[:, :26], color, geo.reshape(len(state), -1)], axis=1)
    return np.concatenate([kernel*phase, kernel*(1-phase), sensing*phase, sensing*(1-phase)], axis=1)


def normalize(state, grid, params):
    s = np.array(state, copy=True)
    s[..., :16] = np.clip((s[..., :16]-params["s_mean"])/params["s_scale"], -5, 5)
    s[..., 8:16] *= s[..., 16:24]
    g = np.clip((grid-params["g_mean"])/params["g_scale"], -5, 5)
    g *= s[:, 25, None, None, None, None]
    return s, g


class Predictor:
    def __init__(self, weights_dir, method):
        if method not in ("act", "rbf"):
            raise ValueError("Select act or rbf")
        self.method = method
        folder = Path(weights_dir)
        self.weights_dir = folder
        with np.load(folder/"multimodal-rbf.npz", allow_pickle=False) as f:
            self.params = dict(f)
        if method == "act":
            self.model = ActionChunkTransformer()
            with np.load(folder/"multimodal-act.npz", allow_pickle=False) as checkpoint:
                self.model.load_state_dict({k: torch.from_numpy(checkpoint[k]) for k in checkpoint.files})
            self.model.eval()

    @torch.inference_mode()
    def predict(self, rgb, geometry, q, effort, phase, progress):
        color, grid, state = features(rgb, geometry, q, effort, phase, progress)
        s, g = normalize(state[None], grid[None], self.params)
        if self.method == "act":
            args = [torch.from_numpy(x) for x in (color[None], g, s)]
            out = self.model(*args)[0][0].numpy()
        else:
            x = rbf_features(color[None], g, s, np.array([progress]))
            out = (x @ self.params["rbf_weights"]).reshape(HORIZON, 8)
        return (out*self.params["y_scale"]).astype(np.float32)
