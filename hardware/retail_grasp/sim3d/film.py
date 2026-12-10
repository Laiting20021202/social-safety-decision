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
        self.print = None
        self.inspections = []
        self.last_released = None
        self.semantic_observer = None
        self.inspected = None
        if not teach:
            from pouch_rgb import ShelfPrint

            self.print = ShelfPrint()

    def register_stroke(self, row_y):
        """Move only the open-pad approach. Restore the original command target for alignment."""
        np = self.np
        # The study generator reads this scalar after withdrawal when it
        # constructs the two standoffs. Keep the final alignment goal fixed.
        target = np.array(row_y, dtype=float)

        def surface(name):
            result = self(name)
            if name == "after_withdrawal" and self.inspections[-1]["accepted"]:
                _, center, rotation = result[:3]
                # Intersect the bag normal with the tool standoff. Limit
                # lateral correction to the existing 25 mm local fit window.
                approach_y = center[1] - .025 * rotation[1, 0]
                target[...] = row_y + np.clip(approach_y - row_y, -.025, .025)
                self.inspections[-1]["stroke_y_m"] = float(target)
            elif name == "after_lower_seam":
                target[...] = row_y
            return result

        return target, surface

    def inspect_unloaded(self, rise):
        """Revisit the last clear view once if the unloaded hand hides the print."""
        name = "after_squaring"
        result = self(name)
        if not self.inspections[-1]["accepted"]:
            yield "reveal_print", rise[::-1], 0.040, 1.3
            result = self(name)
            if not self.inspections[-1]["accepted"]:
                raise RuntimeError("Pouch not localized after changing view")
            yield "restore_standoff", rise, 0.040, 1.3
        self.inspected = result

    def __call__(self, name):
        if self.inspected is not None:
            if name != "after_squaring":
                raise RuntimeError("Unexpected phase after facing inspection")
            result, self.inspected = self.inspected, None
            return result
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
        template = self.examples.get(name)
        if self.teach:
            centers, rotations = t.packets[0].state()
            self.examples.setdefault(name, []).append(
                {
                    "centers": ((centers - p) @ R).round(7).tolist(),
                    "rotations": (R.T @ rotations).round(7).tolist(),
                    "released": self.released,
                }
            )
        elif template is not None:
            entry = template[min(n, len(template) - 1)]
            if entry["released"] != self.released:
                raise ValueError("Invalid held-film phase")
            centers = np.array(entry["centers"]) @ R.T + p
            rotations = R @ np.asarray(entry["rotations"])
        elif not self.released or self.last_released is None:
            raise ValueError(f"Missing film prior for {name}")
        if self.teach or template is not None:
            mesh = t.packets[0].asset.boundary(centers, rotations)
            center = centers.mean(0)
            facing = rotations[len(centers) // 2]
        else:
            # A feedback-triggered correction can reach a phase that did not
            # occur in calibration. Use the last estimate to find the print.
            mesh, center, facing = self.last_released
        board = t.fixture["board_x_m"]
        semantic_phase = self.semantic_observer is not None and name in (
            "after_lift",
            "after_seating",
            "before_bracing",
            "after_withdrawal",
            "after_straightening",
            "after_squaring",
        )
        if semantic_phase:
            estimate = self.semantic_observer(
                mesh, center, facing, loaded=not self.released
            )
            self.inspections.append(
                {
                    "phase": name,
                    "tick": t.tick,
                    "accepted": estimate is not None,
                    "source": "sam3_pouch_mask_rgb_pnp",
                    "fit": estimate,
                }
            )
            if estimate is not None:
                found = np.asarray(estimate["center_m"])
                rotation = np.asarray(estimate["rotation"])
                mesh = (mesh - center) @ (facing @ rotation.T) + found
                center, facing = found, rotation
        elif self.print and name in (
            "after_withdrawal",
            "after_lower_seam",
            "after_straightening",
            "after_squaring",
            "after_corner_alignment",
        ):
            estimate = self.print.observe(t, mesh, center, facing)
            event = {"phase": name, "tick": t.tick, "accepted": estimate is not None}
            if estimate is not None:
                found, rotation, count, rms, camera = estimate
                event.update(
                    center_m=found.tolist(),
                    facing_deg=float(
                        np.rad2deg(np.arctan2(rotation[1, 0], rotation[0, 0]))
                    ),
                    lean_deg=float(
                        np.rad2deg(np.arctan2(rotation[0, 2], rotation[2, 2]))
                    ),
                    samples=count,
                    rms_px=round(rms, 2),
                    camera=camera,
                )
                mesh = (mesh - center) @ (facing @ rotation.T) + found
                center, facing = found, rotation
            self.inspections.append(event)
        if self.released:
            self.last_released = mesh, center, facing
        return (
            mesh,
            center,
            facing,
            np.array([1.0, 0.0, 0.0]),
            board,
            t.fixture["deck_z_m"],
            board,
        )
