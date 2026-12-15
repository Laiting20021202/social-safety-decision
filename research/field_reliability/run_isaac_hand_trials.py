"""Record a fixed-route X9 Isaac hand-intrusion campaign on localhost ROS domain 198."""

import argparse
import csv
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import random
import re
import shutil
import signal
import subprocess
import time

from yaml import safe_load
from isaac_hand_evidence import summarize


ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "hardware/retail_grasp"
DEVICE = "openarm-grasp-isaac-device.service"
VIEW = "openarm-grasp-rviz-isaac.service"
TOPICS = [
    *(f"/camera/{eye}/color/{name}" for eye in ("camera1", "fixed_left")
      for name in ("image_raw/compressed", "camera_info")),
    "/joint_states", "/robot_joint_commands", "/tf", "/tf_static",
    "/left_joint_trajectory_controller/controller_state",
    "/right_joint_trajectory_controller/controller_state",
    *(f"/cod_grasp/{name}" for name in ("detections", "hand_stop", "experiment", "cloud",
       "fixture_cloud", "pouch_cloud", "tracked_pouch", "held_pouch", "recognition", "status")),
]
REQUIRED = {"/joint_states", "/robot_joint_commands", "/cod_grasp/detections",
            "/cod_grasp/hand_stop", "/cod_grasp/experiment", "/cod_grasp/cloud", *TOPICS[:4]}


def interrupt(process):
    if process is not None and process.poll() is None:
        os.killpg(process.pid, signal.SIGINT)
        try:
            process.wait(25)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(10)


def rviz_window():
    tree = subprocess.check_output(["xwininfo", "-root", "-tree"], text=True)
    for uid in re.findall(r'(0x[0-9a-f]+) "[^"]*openarm-rviz-[^"]+grasp-test\.rviz[^"]* - RViz"', tree):
        info = subprocess.check_output(["xprop", "-id", uid, "_NET_WM_PID"], text=True)
        pid = re.search(r"=\s*(\d+)", info)
        if pid:
            try:
                settings = (Path("/proc") / pid[1] / "environ").read_bytes().split(b"\0")
            except FileNotFoundError:
                continue
            if b"ROS_DOMAIN_ID=198" in settings and b"ROS_LOCALHOST_ONLY=1" in settings:
                return uid
    return None


def record_rviz(path, uid):
    started = time.time_ns()
    cmd = ["nice", "-n", "10", "ffmpeg", "-nostdin", "-n", "-loglevel", "error",
           "-f", "x11grab", "-framerate", "10", "-draw_mouse", "0", "-window_id", uid,
           "-i", os.environ["DISPLAY"], "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
           "-an", "-c:v", "libx264", "-threads", "2", "-preset", "veryfast", "-crf", "19",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path / "rviz.mp4")]
    process = subprocess.Popen(cmd, start_new_session=True)
    (path / "rviz-start-ns.txt").write_text(str(started))
    return process


def run_one(settings, path, remote, site):
    path.mkdir()
    remote.mkdir()
    config = path / "condition.json"
    config.write_text(json.dumps(settings, indent=2) + "\n")
    since = int(time.time())
    for service in (DEVICE, VIEW):
        if subprocess.run(["systemctl", "--user", "is-active", "--quiet", service]).returncode == 0:
            raise RuntimeError(f"an Isaac session already owns {service}")

    env = os.environ | dict(OPENARM_ISAAC_HAND_TRIAL=str(config), OPENARM_GRASP_RUN_DIR=str(path),
                            OPENARM_SIM_SITE=str(site),
                            OPENARM_X9_ASSETS=str(site / "outputs/x9-20261211/assets"),
                            OPENARM_HAND_VOXEL_CHECKPOINT=str(site / "outputs/hand_gate/20261210/calibrated-rgb-model/hand-rgb-runtime.pt"),
                            ROS_DOMAIN_ID="198", ROS_LOCALHOST_ONLY="1",
                            RMW_IMPLEMENTATION="rmw_fastrtps_cpp", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                            FASTRTPS_DEFAULT_PROFILES_FILE=str(APP / "sim3d/grasp-loopback.xml"))
    for key in ("FASTDDS_DEFAULT_PROFILES_FILE", "ROS_DISCOVERY_SERVER",
                "OPENARM_HAND_VOXEL_DISPLAY_ONLY", "OPENARM_SIM_HAND_PREVIEW"):
        env.pop(key, None)
    bag = remote / "bag"
    camera = None
    interrupted = False
    with (path / "bag.log").open("w") as bag_log, (path / "app.log").open("w") as app_log:
        recorder = subprocess.Popen(
            ["ros2", "bag", "record", "-s", "sqlite3", "-o", str(bag), "--max-cache-size", "67108864",
             "--max-bag-size", "90000000", "--compression-mode", "file",
             "--compression-format", "zstd", "--compression-threads", "2", *TOPICS],
            stdout=bag_log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        command = [str(APP / "voxel-grasp-test"), "--isaac", "--start", "--hand", settings["condition"]]
        terminal, slave = os.openpty()
        app = subprocess.Popen(command, stdin=slave, stdout=app_log, stderr=subprocess.STDOUT,
                               env=env, start_new_session=True)
        os.close(slave)
        deadline = time.monotonic() + 13*60
        try:
            while app.poll() is None and recorder.poll() is None and time.monotonic() < deadline:
                if settings["video"] and camera is None and (window := rviz_window()):
                    camera = record_rviz(path, window)
                time.sleep(.25)
        except KeyboardInterrupt:
            interrupted = True
        finally:
            interrupt(app)
            os.close(terminal)
            interrupt(camera)
            interrupt(recorder)
            subprocess.run(["systemctl", "--user", "stop", VIEW, DEVICE], check=False,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    with (path / "rviz.log").open("w") as log:
        subprocess.run(["journalctl", "--user", "-u", VIEW, "--since", f"@{since}", "-o", "cat", "--no-pager"],
                       stdout=log, check=False)
    metadata_path = bag / "metadata.yaml"
    metadata = safe_load(metadata_path.read_text())["rosbag2_bagfile_information"] if metadata_path.is_file() else {}
    counts = {entry["topic_metadata"]["name"]: entry["message_count"]
              for entry in metadata.get("topics_with_message_count", [])}
    missing = sorted(topic for topic in REQUIRED if not counts.get(topic))
    events = [json.loads(line) for line in (path / "app.log").read_text().splitlines() if line.startswith('{"time":')]
    summary = dict(**settings, exit_code=app.returncode, bag_messages=metadata.get("message_count", 0),
                   missing_topics=missing, completed=any(e["event"] == "cycle_complete" and e.get("returned_to_rest")
                                                        for e in events),
                   stop=[line for line in (path / "app.log").read_text().splitlines() if line.startswith("STOP:")],
                   bag_duration_ns=metadata.get("duration", {}).get("nanoseconds", 0),
                   interrupted=interrupted)
    (path / "run.json").write_text(json.dumps(summary, indent=2) + "\n")
    # The bag is already on the archival volume. Verify the copy of the local logs
    # and simulator ground truth before reusing the local working space.
    copy = ["rsync", "-rlt", "--omit-link-times", str(path) + "/", str(remote / "evidence") + "/"]
    subprocess.run(copy, check=True)
    if subprocess.check_output(copy[:3] + ["-cni"] + copy[3:]).strip():
        raise RuntimeError(f"Evidence copy differs at {remote}")
    if settings["id"].startswith("formal-"):
        try:
            shutil.rmtree(path)
        except PermissionError as error:
            print(f"Kept container-owned scratch files after verified archive: {error}", flush=True)
        else:
            path.symlink_to(remote / "evidence", target_is_directory=True)
    print(json.dumps(summary), flush=True)
    return summary


def schedule(phase):
    grid = list(product(("left", "right"), ("inside", "outside"), (1., 2.)))
    if phase == "pilot":
        return [(0, *cell) for cell in grid if cell[2] == 1.]
    randomizer = random.Random(20261214)
    orders = [randomizer.sample(grid, len(grid)) for _ in range(10)]
    return [(number, *cell) for number, group in enumerate(orders, 1) for cell in group]


def demo_ready(row, archive, condition):
    """Only retire a camera capture after a complete, unambiguous demonstration."""
    if not (row.get("condition") == condition and row.get("video") and row.get("completed")
            and row.get("endpoint_passed") and not row.get("missing_topics")):
        return False
    evidence = archive / row["id"] / "evidence"
    rviz = evidence / "rviz.mp4"
    plant = next(evidence.glob("isaac-grasp-*"), None)
    if (not rviz.is_file() or not rviz.stat().st_size or plant is None
            or not all(any((plant / name).glob("*.jpg")) for name in ("shoulder", "overview"))):
        return False
    if condition == "inside":
        return bool(row.get("geometric_stop") and row.get("settled_ns") is not None
                    and row.get("hand_stop_assertions") and not row.get("contacts"))
    return bool(row.get("localized_3d_green_with_motion") and row.get("dual_rgb_positive_packets")
                and row.get("hand_stop_assertions") == 0 and row.get("interrupted_during_visit") is False)


def score_run(archived):
    result = archived / "metrics.json"
    if result.is_file():
        return json.loads(result.read_text())
    diagnostic = json.loads((archived / "evidence/run.json").read_text())
    if not diagnostic["missing_topics"]:
        try:
            diagnostic = summarize(archived / "bag", archived / "evidence")
        except (ValueError, RuntimeError, OSError, KeyError, StopIteration) as error:
            diagnostic["analysis_error"] = f"{type(error).__name__}: {error}"
    result.write_text(json.dumps(diagnostic, indent=2, allow_nan=False) + "\n")
    return diagnostic


def write_campaign_table(root, scores):
    fields = ["id", "side", "condition", "hand_speed_scale", "arm_speed_scale", "trigger_x_m", "hand_endpoint",
              "task_completed", "success", "observation_gap_holds", "reason"]
    table = root / "trial-results.csv"
    temp = table.with_suffix(".tmp")
    with temp.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for row in scores:
            endpoint = row.get("endpoint_passed")
            complete = row["completed"]
            success = endpoint is True and complete
            if success:
                reason = ""
            elif row.get("analysis_error"):
                reason = row["analysis_error"]
            elif row["missing_topics"]:
                reason = "incomplete rosbag"
            elif row.get("contacts"):
                reason = "visitor contact" + (f"; {row['stop'][0]}" if row["stop"] else "")
            elif row["stop"]:
                reason = row["stop"][0]
            elif not row.get("visitor"):
                reason = "visitor trigger not reached"
            elif not (row.get("hand_approach") or {}).get("timing_verified"):
                reason = "configured hand approach not verified"
            elif row.get("arm_speed_verified") is False:
                reason = "configured arm transit speed not verified"
            elif row.get("first_visible_ns") is None:
                reason = "hand outside both views"
            elif row.get("first_detection_ns") is None:
                reason = "no RGB hand detection"
            elif not row.get("valid_3d_checks"):
                reason = "no current 3D hand localization"
            elif row["condition"] == "outside" and row.get("first_stop_command"):
                reason = "hand stop during the outside trial"
            elif row.get("image_gap_holds"):
                reason = "camera observation gap"
            elif (row["condition"] == "outside" and row.get("clear_3d_green_with_motion")
                  and not row.get("localized_3d_green_with_motion")):
                reason = "E hand box missed the same-exposure simulator hand during motion"
            elif not endpoint:
                reason = "the expected sweep and motion endpoint did not occur"
            elif not complete:
                reason = "take, place and return not completed"
            else:
                reason = ""
            writer.writerow({**{key: row[key] for key in fields[:6]}, "hand_endpoint": endpoint,
                             "task_completed": complete, "success": success,
                             "observation_gap_holds": len(row.get("image_gap_holds", [])), "reason": reason})
    temp.replace(table)


def campaign_provenance(site, arm_speed_scale, trigger_x_m):
    revision = subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"], text=True).strip()
    diff = subprocess.check_output(["git", "-C", ROOT, "diff", "--binary", "HEAD", "--", "hardware/retail_grasp"])
    model = site / "outputs/hand_gate/20261210/calibrated-rgb-model/hand-rgb-runtime.pt"
    return dict(commit=revision, runtime_diff_sha256=hashlib.sha256(diff).hexdigest(),
                model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
                trigger_x_m=trigger_x_m, arm_speed_scale=arm_speed_scale,
                runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                analyzer_sha256=hashlib.sha256(Path(__file__).with_name("isaac_hand_evidence.py").read_bytes()).hexdigest()), diff


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("pilot", "formal"))
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--site", type=Path, required=True)
    parser.add_argument("--only", choices=("left-inside", "left-outside", "right-inside", "right-outside"))
    parser.add_argument("--video", action="store_true", help="Record five panes for the selected pilot")
    parser.add_argument("--first-pair-only", action="store_true",
                        help="Record just the first inside and outside trials of the formal schedule")
    parser.add_argument("--arm-speed-scale", type=float, choices=(1., 1.5, 2.), default=1.,
                        help="Fixed taught arm transit-rate multiplier for every trial")
    parser.add_argument("--trigger-x-m", type=float, default=.180,
                        help="Measured fingertip X at which the visitor begins the reach")
    args = parser.parse_args()
    if args.first_pair_only and args.phase != "formal":
        parser.error("--first-pair-only is for the formal schedule")
    if args.only and args.phase != "pilot":
        parser.error("--only is for one pilot condition")
    if args.video and not args.only:
        parser.error("--video requires a single pilot condition")
    if not .10 <= args.trigger_x_m <= .24:
        parser.error("The trigger must be within the validated carry workspace")
    args.scratch.mkdir(parents=True, exist_ok=True)
    args.archive.mkdir(parents=True, exist_ok=True)
    scratch, archive = args.scratch.resolve(), args.archive.resolve()
    if scratch.is_relative_to(archive) or archive.is_relative_to(scratch):
        parser.error("Scratch and archive must be separate directories")
    provenance, diff = campaign_provenance(args.site, args.arm_speed_scale, args.trigger_x_m)
    manifest = args.archive / f"{args.phase}-provenance.json"
    if manifest.exists() and json.loads(manifest.read_text()) != provenance:
        parser.error("The archive already contains a different version of the runtime")
    if diff:
        (args.archive / f"{args.phase}-runtime.patch").write_bytes(diff)
    manifest.write_text(json.dumps(provenance, indent=2) + "\n")
    scores = []
    order = schedule(args.phase)
    if args.first_pair_only:
        order = order[:2]
    for repeat, side, condition, speed in order:
        if args.only and args.only != f"{side}-{condition}":
            continue
        name = f"{args.phase}-{repeat:02d}-{side}-{condition}-hand-{speed:g}x"
        local, archived = args.scratch / name, args.archive / name
        if not (archived / "evidence/run.json").is_file():
            record_video = args.video
            if args.phase == "formal" and side == "left" and speed == 1.:
                record_video = not any(demo_ready(row, archive, condition) for row in scores)
            outcome = run_one(dict(id=name, side=side, condition=condition,
                                   hand_speed_scale=speed, arm_speed_scale=args.arm_speed_scale,
                                   trigger_x_m=args.trigger_x_m, video=record_video), local, archived, args.site)
            if outcome["interrupted"]:
                return
        if args.phase == "formal":
            scores.append(score_run(archived))
            write_campaign_table(args.archive, scores)


if __name__ == "__main__":
    main()
