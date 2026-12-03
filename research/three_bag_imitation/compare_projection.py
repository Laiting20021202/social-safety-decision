"""Compare how two frozen policies survive projection on identical measured inputs.

Replay uses the reserved demonstration. Nominal references are slices of the
training-only movement primitive starting at measured q. No future positions
from the held-out recording enter the reference or either model.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from multimodal_policy import PHASES, Predictor
from policy import Arm, Policy, smooth
from study_control import project_chunk
from train_multimodal import dataset, read_record


def run(args):
    torch.set_num_threads(1)
    reference = json.loads(args.split.read_text())["holdout"]
    record = read_record(args.demos, reference)
    ann = json.loads((args.models/"multimodal-training.json").read_text())
    median = ann["phase_reference_s"]
    rgb, grids, states, _, positions = dataset([record], [reference], args.cache, median)
    predictors = [Predictor(args.models, m) for m in ("rbf", "act")]
    nominal = Policy(args.models/"three-bag-bc.npz")
    arm = Arm(record[0]/"robot.urdf")
    values = []
    commanded = []
    phases = []
    start_corrections = []
    for c, g, state, q in zip(rgb, grids, states, positions):
        kind = 0 if state[26] else 1
        phase, u = PHASES[kind], float(state[27])
        # Sim carry and return split into three chunks of these durations.
        duration = [4.5/3, 2.5/3][kind]
        end = min(1., u+duration/median[kind])
        if end-u < .01:
            continue
        # The passive recorded elbow rests about 0.001 rad below its URDF limit.
        # Keep the raw encoder vector in both policy inputs; use the nearest
        # admissible reference only for this paired mathematical replay.
        start = np.r_[np.clip(q[:7], arm.lower, arm.upper), q[7]]
        offset = np.max(np.abs(start[:7]-q[:7]))
        if offset > .005:
            continue
        start_corrections.append(offset)
        p = nominal.learned(phase, np.linspace(u,end,16))[:, :7]
        path = np.clip(start[:7]+p-p[0], arm.lower, arm.upper)
        color = np.rint(c.transpose(0,2,3,1)*255).astype(np.uint8)
        inputs = color, g if state[25] else None, q, np.where(state[16:24], state[8:16], np.nan), phase, u
        old, new = [], []
        old_paths, new_paths = [], []
        for pred in predictors:
            chunk = pred.predict(*inputs)
            old.append(np.clip(start[:7]+chunk[-1,:7]-path[len(path)//2], -.04,.04))
            old_path = np.clip(path + np.sin(np.linspace(0, np.pi, len(path)))[:, None]**2*old[-1],
                               arm.lower, arm.upper)
            new_path, correction, _, times = project_chunk(path, start, chunk, duration, arm.lower, arm.upper)
            new.append(correction[-1])
            for pth, group in ((old_path, old_paths), (new_path, new_paths)):
                arc = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(pth,axis=0),axis=1))]
                group.append(np.column_stack([np.interp(smooth(times/duration)*arc[-1],arc,qj) for qj in pth.T]))
        commanded.append((old_paths,new_paths))
        phases.append(phase)
        values.append((old, new))
    values = np.asarray(values)
    result = dict(session=reference["session"], windows=len(values), horizons="last 0.8 s sample",
                  reference="measured current q plus the train-only RBF nominal curve, time since stage entry",
                  max_reference_start_clip_rad=float(max(start_corrections)),
                  reference_start_clipped_windows=int(np.count_nonzero(start_corrections)), comparison={})
    for i, name in enumerate(("midpoint_axis_clip","time_aligned_joint_norm")):
        x = values[:,i]
        d = np.abs(x[:,0]-x[:,1])
        physical_pairs = np.asarray(commanded)[:, i]
        differences = np.linalg.norm(physical_pairs[:,0]-physical_pairs[:,1], axis=2)
        result["comparison"][name] = dict(
            median_scheduled_joint_vector_difference_rad=float(np.median(differences)),
            by_phase_median_scheduled_difference_rad={p:float(np.median(differences[np.array(phases)==p])) for p in PHASES},
            exactly_equal_joint_fraction=float(np.mean(d < 1e-7)),
            median_difference_norm_rad=float(np.median(np.linalg.norm(x[:,0]-x[:,1],axis=1))),
            maximum_applied_l2_rad=float(np.linalg.norm(x,axis=2).max()))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps(result))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("split","demos","cache","models","output"):
        cli.add_argument("--"+arg, required=True, type=Path)
    run(cli.parse_args())
