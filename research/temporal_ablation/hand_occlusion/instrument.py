"""Install the visual occlusion experiment into a disposable Isaac device tree."""

import subprocess
import sys
from pathlib import Path

PIN = "f3c23bd570709c15016b4837bfc93eb8e12fc86f"


def install(root):
    src = root / "hardware/retail_grasp/sim3d"
    assert (
        subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip() == PIN
    )
    for name in ("x9_visitor.py", "grasp_device.py"):
        path = src / name
        assert (
            subprocess.check_output(["git", "-C", root, "show", f"{PIN}:{path.relative_to(root)}"])
            == path.read_bytes()
        )
    if (src / "occlusion_device.py").exists():
        raise FileExistsError("Use a new detached runtime checkout")
    actor = src / "x9_visitor.py"
    s = actor.read_text()
    s = s.replace("output, experiment=None):", 'output, experiment=None, prefix="Shopper"):')
    s = s.replace('stage, "/World/Shopper")', 'stage, f"/World/{prefix}")')
    s = s.replace('stage, f"/World/ShopperLink', 'stage, f"/World/{prefix}Link')
    assert s.count('prefix="Shopper"') == 1 and s.count('f"/World/{prefix}') == 2
    actor.write_text(s)
    path = src / "grasp_device.py"
    t = path.read_text()

    def add(at, code):
        nonlocal t
        assert t.count(at) == 1, at
        t = t.replace(at, at + code)

    add(
        "    visitor = None\n",
        """    secondary = None
    screen = None
    active_screen = None
    last_entry = None
""",
    )
    add(
        "            visitor = Shopper(SimpleNamespace(world=world), 120, OUT, experiment)\n",
        """            if experiment and "screen" in experiment:
                from sim3d.occlusion_device import DisplayCard
                screen = DisplayCard(world.stage, experiment["screen"], OUT)
                visitor.mesh.MakeInvisible()
                if experiment["dual_reach"]:
                    extra = OUT/"other"
                    extra.mkdir()
                    secondary = Shopper(SimpleNamespace(world=world), 120, extra,
                                        dict(experiment,side="left"),prefix="OtherShopper")
                    secondary.mesh.MakeInvisible()
""",
    )
    add(
        "                        visitor.start = steps\n",
        """                        last_entry = steps
                        if secondary:
                            secondary.start = steps
                            secondary.mesh.MakeVisible()
""",
    )
    add(
        "                    visitor.natural_reach(steps, scenario=hand_scenario)\n                    if experiment and not visitor_target_logged and visitor.start is not None:\n",
        "",
    )
    t = t.replace(
        "                    if experiment and not visitor_target_logged and visitor.start is not None:",
        """                    if secondary:
                        secondary.natural_reach(steps, scenario="outside-reach")
                    if experiment and not visitor_target_logged and visitor.start is not None:""",
    )
    add(
        "                wrist.pose(hand_frame @ wrist_mount)\n",
        """                if screen is not None and last_entry is not None:
                    active_screen = screen.move((steps-last_entry)/120.)
""",
    )
    add(
        "                                            visible_pixels=[chest.visible_pixels(vertices), wrist.visible_pixels(vertices)])\n",
        """                            if screen is not None:
                                screen.measure(exposure, (chest, wrist), secondary, active_screen,
                                               (steps-last_entry)/120.)
""",
    )
    path.write_text(t)
    (src / "occlusion_device.py").write_bytes(
        Path(__file__).with_name("occlusion_device.py").read_bytes()
    )


if __name__ == "__main__":
    install(Path(sys.argv[1]).resolve())
