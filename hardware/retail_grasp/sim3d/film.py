"""Learn a deformable pouch template once. Reuse FK and the known feed mark on test."""

import json
from pathlib import Path


class Film:
    def __init__(self, lab, trial, teach):
        self.t = trial
        self.np = lab.np
        self.teach = teach
        self.file = Path(__file__).with_name("film-prior.json")
        self.count = {}
        self.released = False
        self.examples = {} if teach else json.loads(self.file.read_text())["examples"]

    def __call__(self, name):
        # Simulated object state is used only in a separate calibration run.
        t, np = self.t, self.np
        n = self.count.get(name, 0)
        self.count[name] = n + 1
        if name == "after_opening":
            self.released = True
        pose = (
            np.eye(4)
            if self.released
            else t.arm.fk(t.robot.get_joint_positions()[t.ri])
        )
        R, p = pose[:3, :3], pose[:3, 3]
        if self.teach:
            centers, rotations = t.packets[0].state()
            self.examples.setdefault(name, []).append(
                {
                    "centers": ((centers - p) @ R).round(7).tolist(),
                    "rotations": (R.T @ rotations).round(7).tolist(),
                    "released": self.released,
                }
            )
        else:
            rows = self.examples[name]
            entry = rows[min(n, len(rows) - 1)]
            if entry["released"] != self.released:
                raise ValueError("Invalid held-film phase")
            centers = np.array(entry["centers"]) @ R.T + p
            rotations = R @ np.asarray(entry["rotations"])
        mesh = t.packets[0].asset.boundary(centers, rotations)
        board = t.fixture["board_x_m"]
        return (
            mesh,
            centers.mean(0),
            rotations[len(centers) // 2],
            np.array([1.0, 0.0, 0.0]),
            board,
            t.fixture["deck_z_m"],
            board,
        )
