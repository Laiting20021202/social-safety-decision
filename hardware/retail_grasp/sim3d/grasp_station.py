"""Launch the Isaac device and native Humble controllers for the workstation grasp test."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np

from grasp_test import HERE, REFERENCE, RUN_DIR, STATE, isaac_io
from route import JOINTS, LEFT_FINGER
from sim3d.hand_controllers import controllers
import station


def scene_assets(root):
    override = os.environ.get("OPENARM_SIM_SITE")
    if override:
        sites = [Path(override)]
    else:
        listing = subprocess.check_output(["git", "-C", root, "worktree", "list", "--porcelain"])
        sites = [root, *(Path(os.fsdecode(s[9:])) for s in listing.splitlines() if s.startswith(b"worktree "))]
    for site in sites:
        models = sorted((site / "outputs/isaac_retail/usd").glob("*/openarm_v10_bimanual.usd"))
        if len(models) == 1 and (site / "research/three_bag_imitation/thin_pouch/laminate_body.py").is_file():
            return site, models[0]
    raise RuntimeError("Set OPENARM_SIM_SITE to the checkout with the OpenArm V10 USD and thin_pouch assets")


def wait_device(plant, marker, timeout):
    until = time.monotonic() + timeout
    while not marker.is_file():
        if plant.poll() is not None or time.monotonic() >= until:
            raise RuntimeError(f"Isaac did not reach {marker.name}. See {marker.parent}/isaac.log")
        time.sleep(.2)


def device(out, *, hand, feed_offset_mm):
    if not isaac_io():
        raise RuntimeError("Use openarm-cod-test grasp-test --isaac")
    root = HERE.parents[1]
    site, usd = scene_assets(root)
    _, runtime, _ = station.temporal_sources()
    model = out / "model"
    model.mkdir()
    shutil.copyfile(REFERENCE / "native.urdf", model / "native.urdf")
    request = json.loads((REFERENCE / "request.json").read_text())
    if station.digest(REFERENCE / "data.npz") != request["capture_sha256"]:
        raise ValueError("The textured workcell depth differs from its recorded survey")
    names = [*JOINTS, LEFT_FINGER]
    # Start the simulated encoders at the documented, supported in-range pose.
    q = [max(0., request["joints"][n]) if "finger" in n else request["joints"][n] for n in names]
    anchor = out / "preview-anchor.npy"
    if os.environ.get("OPENARM_SIM_HAND_PREVIEW") == "1" and anchor.is_file():
        q = np.load(anchor, allow_pickle=False)
        if q.shape != (len(names),) or not np.isfinite(q).all():
            raise ValueError("The stationary Isaac preview anchor must contain the native joint vector")
    np.savez(out / "anchor.npz", names=names, q=q)
    container = "openarm-grasp-" + out.name.removeprefix("isaac-grasp-")
    mounts = [(HERE, "/grasp"), (REFERENCE, "/survey"), (runtime / "config", "/camera-rig"),
              (usd.parent, "/robot"), (site / "research/three_bag_imitation", "/task"),
              (site / "src/openarm_sim", "/sim-code"), (HERE / "sim3d/grasp-loopback.xml", "/fastdds.xml")]
    if os.environ.get("OPENARM_X9_ASSETS"):
        assets = Path(os.environ["OPENARM_X9_ASSETS"]).resolve()
        tidy = Path.home() / "Downloads/tidybot_isaac_local_2"
        for path in (assets / "main_with_colliders.usd", assets / "Sheila_anim.usd", assets / "aisle_shoppers.usdc",
                     tidy / "payloads/instances.usda", assets / "products.usdc"):
            if not path.is_file():
                raise FileNotFoundError(path)
        mounts.extend([(assets, "/x9"), (tidy, "/tidy")])
        for view in ("shoulder", "overview"):
            (out / view).mkdir(exist_ok=True)
    if hand and not os.environ.get("OPENARM_X9_ASSETS"):
        rig = Path(os.environ.get("SIM_HAND_RIG", Path.home() / ".local/state/openarm-readiness/hand-study-20261206/hand/rig.npz"))
        if not rig.is_file() or not (site / "hardware/isaac_curl/libhand_scene.py").is_file():
            raise RuntimeError("The Isaac visitor requires libhand_scene.py and SIM_HAND_RIG (see sim3d/prepare-hand.sh)")
        mounts.extend([(rig, "/hand-rig.npz"), (site / "hardware/isaac_curl", "/curl")])
    cmd = ["docker", "run", "--rm", "--init", "--pull=never", "--name", container, "--network", "host",
           "--gpus", "all", "--shm-size=1g", "-e", "ACCEPT_EULA=Y", "-e", "PRIVACY_CONSENT=N",
           "-e", "NVIDIA_DRIVER_CAPABILITIES=all", "-e", "ROS_DOMAIN_ID", "-e", "ROS_LOCALHOST_ONLY",
           "-e", "RMW_IMPLEMENTATION", "-e", "ROS_DISTRO=humble", "-e", "FASTRTPS_DEFAULT_PROFILES_FILE=/fastdds.xml",
           "-e", f"OPENARM_SIM_VISITOR={hand or 'none'}", "-e", "OPENARM_SIM_HAND_PREVIEW",
           "-e", f"OPENARM_FEED_OFFSET_MM={feed_offset_mm}", "-e", "PYTHONPATH=/grasp:/task:/sim-code:/curl", "-e", "PYTHONUNBUFFERED=1", "-e", "OPENBLAS_NUM_THREADS=1",
           "-v", f"{out}:/out", "-v", "laiting-isaac-rtx-cache:/root/.cache",
           "-v", "laiting-isaac-kit-cache:/isaac-sim/kit/cache"]
    for src, dest in mounts:
        cmd.extend(["-v", f"{src}:{dest}:ro"])
    cmd.extend(["social-safety-decision-isaac:4.5.0", "bash", "-c",
                'export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:/isaac-sim/exts/isaacsim.ros2.bridge/humble/lib"; '
                'exec /isaac-sim/python.sh /grasp/sim3d/grasp_device.py'])
    with (out / "isaac.log").open("w") as log:
        plant = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_device(plant, out / "device.ready", 180)
            with controllers(out, workstation=True):
                wait_device(plant, out / "actuator-link.ready", 20)
                manifest = dict(domain=198, workstation=str(HERE / "grasp_test.py"),
                                application_sha256=station.digest(HERE / "grasp_test.py"),
                                rviz_sha256=station.digest(HERE / "grasp-test.rviz"),
                                controller_yaml_sha256=station.digest(model / "openarm_v10_bimanual_controllers.yaml"),
                                urdf_sha256=station.digest(model / "native.urdf"), camera_rig_sha256=station.digest(
                                    runtime / "config/camera-calibration.json"), survey_sha256=request["capture_sha256"],
                                print_size_m=request["chest"]["print_scale_m"], robot_usd=str(usd), simulated_visitor=bool(hand),
                                hand_scenario=hand or "none", feed_offset_mm=feed_offset_mm)
                (out / "device.json").write_text(json.dumps(manifest, indent=2))
                (out / "station.ready").touch()
                while plant.poll() is None:
                    if (out / "trial.finished").exists() and not unit_active(VIEWER):
                        break
                    time.sleep(1.)
                if plant.poll() is not None:
                    raise RuntimeError(f"Isaac device exited. See {out}/isaac.log")
        finally:
            (out / "stop").touch()
            try:
                plant.wait(timeout=10)
            except subprocess.TimeoutExpired:
                subprocess.run(["docker", "stop", "-t", "3", container], stdout=subprocess.DEVNULL, check=False)
                plant.wait(timeout=10)


DEVICE = "openarm-grasp-isaac-device.service"
VIEWER = "openarm-grasp-rviz-isaac.service"


def unit_active(unit):
    return subprocess.run(["systemctl", "--user", "is-active", "--quiet", unit]).returncode == 0


def start(mode, *, hand=None, feed_offset_mm=0.):
    if not isaac_io():
        raise RuntimeError("Use openarm-cod-test grasp-test --isaac")
    trial = os.environ.get("OPENARM_ISAAC_HAND_TRIAL")
    if trial:
        trial = json.loads(Path(trial).read_text())
        if (mode != "--start" or not os.environ.get("OPENARM_X9_ASSETS")
                or hand not in ("inside", "outside") or hand != trial["condition"]
                or trial["side"] not in ("left", "right")
                or trial["hand_speed_scale"] not in (1., 2.)
                or trial["arm_speed_scale"] not in (1., 1.5, 2.)
                or not .1 <= trial["trigger_x_m"] <= .24
                or not isinstance(trial["video"], bool)):
            raise ValueError("Invalid Isaac hand trial settings")
    STATE.mkdir(parents=True, exist_ok=True)
    with (STATE / "isaac-domain-198.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("An Isaac grasp test is already running") from None
        if unit_active(DEVICE):
            subprocess.run(["systemctl", "--user", "stop", DEVICE], check=True)
        RUN_DIR.mkdir(parents=True, exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix="isaac-grasp-", dir=RUN_DIR))
        if trial:
            (out / "hand-trial.json").write_text(json.dumps(trial))
        print(f"Isaac device log {out}", flush=True)
        args = ["systemd-run", "--user", "--quiet", "--collect", "--unit="+DEVICE,
                "--property=KillMode=mixed", "--property=TimeoutStopSec=25",
                "--property=UnsetEnvironment=FASTDDS_DEFAULT_PROFILES_FILE ROS_DISCOVERY_SERVER"]
        for key in ("ROS_DOMAIN_ID", "ROS_LOCALHOST_ONLY", "RMW_IMPLEMENTATION", "FASTRTPS_DEFAULT_PROFILES_FILE",
                    "OPENARM_GRASP_IO", "OPENARM_SIM_SITE", "OPENARM_STUDY_CACHE", "OPENARM_TEST_IMAGE",
                    "MAST3R_ROOT", "SIM_HAND_RIG", "OPENARM_SIM_HAND_PREVIEW", "PYTHONPATH",
                    "OPENARM_X9_ASSETS"):
            if key in os.environ:
                args.append("--setenv="+key+"="+os.environ[key])
        subprocess.run([*args, "/bin/bash", "-c", 'source /opt/ros/humble/setup.bash; exec "$@"', "isaac-device",
                        sys.executable, "-u", str(Path(__file__).resolve()), "--device", str(out),
                        "--feed-offset-mm", str(feed_offset_mm), *(["--hand", hand] if hand else [])], check=True)
        try:
            until = time.monotonic() + 225
            while not (out / "station.ready").exists():
                if not unit_active(DEVICE) or time.monotonic() > until:
                    raise RuntimeError(f"Isaac device startup failed. See {out}/isaac.log and journalctl --user -u {DEVICE}")
                time.sleep(.25)
            if os.environ.get("OPENARM_X9_ASSETS"):
                from sim3d.x9_survey import calibrate
                reference = calibrate(out, REFERENCE)
                os.environ["OPENARM_X9_REFERENCE"] = str(reference)
                os.environ["OPENARM_X9_DIGEST"] = station.digest(reference / "request.json")
            with subprocess.Popen([sys.executable, "-u", HERE / "grasp_test.py", mode]) as trial:
                try:
                    while trial.poll() is None:
                        if time.time() - (out / "actuator-link.ready").stat().st_mtime > 8:
                            raise RuntimeError(f"Lost the simulated actuator link. See {out}/isaac.log")
                        time.sleep(.25)
                    return trial.returncode
                finally:
                    if trial.poll() is None:
                        trial.terminate()
        except BaseException:
            if unit_active(DEVICE):
                subprocess.run(["systemctl", "--user", "stop", DEVICE], check=False)
            raise
        finally:
            # Like a manually started driver, the device keeps streaming while the viewer is open.
            (out / "trial.finished").touch()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    for name in ("start", "preview"):
        modes.add_argument("--" + name, dest="mode", action="store_const", const="--" + name)
    modes.add_argument("--device", type=Path, metavar="RUN", help=argparse.SUPPRESS)
    parser.add_argument("--hand", nargs="?", const="inside", choices=("inside", "outside"),
                        help="Introduce a visitor during transport")
    parser.add_argument("--feed-offset-mm", type=float, default=0., help="Shift the supplied film along its length")
    args = parser.parse_args()
    if not np.isfinite(args.feed_offset_mm) or abs(args.feed_offset_mm) > 10:
        parser.error("Feed offset must be within ±10 mm of the measured pose")
    static_hand = os.environ.get("OPENARM_SIM_HAND_PREVIEW") == "1"
    if static_hand and args.device is None and (args.mode != "--preview" or not args.hand or args.feed_offset_mm):
        parser.error("The static hand fixture requires --preview with --hand and no feed offset")
    if (args.hand or args.feed_offset_mm) and args.device is None and args.mode != "--start" and not static_hand:
        parser.error("Scene conditions require --start")
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        if args.device is not None:
            device(args.device, hand=args.hand, feed_offset_mm=args.feed_offset_mm)
        else:
            sys.exit(start(args.mode, hand=args.hand, feed_offset_mm=args.feed_offset_mm))
    except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as error:
        sys.exit(f"Isaac grasp: {error}")
