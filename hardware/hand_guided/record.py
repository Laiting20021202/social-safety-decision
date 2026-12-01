"""Interactive data recorder for a supported right-arm demonstration."""
import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import select
import subprocess
import sys
import time

import cv2
import numpy as np
import rclpy

from dataset import NEXT, VIEWS, Session, new_directory, review, tile
from observe import CAMERA_SLOP, SLOP, MotorWatch, Observer, preflight


def run(args, folder, watch):
    cameras = dict(chest=args.chest_camera, left=args.left_camera)
    serials = dict(chest=args.chest_serial, left=args.left_serial)
    session = Session(folder, cameras, serials) if args.mode == "record" else None
    ready = supported = False
    last_image = None
    final_mark = None
    reason = "interrupted"

    def raw_joints(stamp, state):
        if supported and node.inventory_ready() and watch.ready():
            session.record_joints(stamp, state)

    def sample(stamps, motion, views):
        nonlocal last_image, final_mark
        if not node.inventory_ready() or not watch.ready():
            return
        if last_image is None or args.preview:
            last_image = np.hstack([tile(views[v][0], v, 480, 340) for v in VIEWS])
        if ready and supported:
            bag = session.meta["completed_bags"] + 1
            mark = session.capture(stamps, motion, views)
            if mark == "done":
                attempt = session.meta["attempts"][-1]
                result = "已收錄" if attempt["status"] == "accepted" else "需要重錄 " + attempt["reason"]
                print(f"第 {bag} 包{result}", flush=True)
            if mark == "done" and session.meta["completed_bags"] == 3:
                final_mark = time.monotonic(), max(stamps.values())
            elif mark:
                print(f"已記 {mark}。第 {session.meta['completed_bags'] + 1} 包下一個標記 "
                      f"{NEXT[session.phase]}（Enter）", flush=True)

    node = Observer(cameras, args.transport, sample, raw_joints)
    if session:
        session.meta.update(can_host=args.can_host, topics=node.topics, ros_domain=int(os.environ["ROS_DOMAIN_ID"]),
                            transport=args.transport, camera_slop_s=CAMERA_SLOP, max_tuple_slop_s=SLOP)
        session.save()
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=.015)
            if not watch.ready() or not node.inventory_ready() or last_image is None:
                if time.monotonic() - node.started > 12:
                    raise RuntimeError(f"Inputs unavailable. Check /robot_description, the project encoder gateway and both cameras: {node.topics}")
                continue
            if time.monotonic() - node.last_sample > .5:
                raise RuntimeError("Lost synchronized camera or encoder feedback")
            if not ready:
                preview = folder / "preview.jpg"
                if not cv2.imwrite(str(preview), last_image):
                    raise OSError("Could not save camera preview")
                print(f"收到雙機位、雙臂空間姿態、關節及 16 個馬達的未使能回報。雙鏡預覽 {preview}", flush=True)
                if args.mode == "check":
                    return
                ready = True
                (folder / "robot.urdf").write_bytes(node.model_xml.encode())
                session.meta["robot_description_sha256"] = node.model_hash
                session.save()
                print("請確認胸口和固定左側是兩個正確機位，能看到右爪、三包和擺放位置。現場支撐已承重、"
                      "已確認可手帶與操作夾爪、有人可及實體急停時，輸入 SUPPORTED。", flush=True)
            if args.preview:
                cv2.imshow("OpenArm - chest and fixed left", last_image)
                cv2.waitKey(1)
            if final_mark is not None:
                requested, last_frame = final_mark
                if time.monotonic() - requested > 2:
                    raise RuntimeError("Missing final controller or motor-state confirmation")
                if node.inventory_requested <= requested or not watch.confirmed_after(last_frame):
                    continue
                session.close()
                review(folder)
                print(f"三包示範已完成 {folder}", flush=True)
                return
            if not select.select([sys.stdin], [], [], 0)[0]:
                continue
            line = sys.stdin.readline()
            if not line or line.strip().lower() == "quit":
                reason = "operator ended the session"
                break
            cmd = line.strip()
            if not supported:
                supported = cmd == "SUPPORTED"
                if supported:
                    session.meta["onsite_support_confirmed_ns"] = time.time_ns()
                    session.save()
                    print("第 1 包。每包依序按 Enter 四次：開始接近、已夾住、已放開、已退手。"
                          "可輸入 redo 重錄本包，quit 結束。", flush=True)
                continue
            if cmd.lower() == "redo":
                session.reject("operator requested another attempt")
                print(f"重新擺好第 {session.meta['completed_bags'] + 1} 包後按 Enter。", flush=True)
                continue
            try:
                session.command(cmd.lower(), time.time_ns())
            except ValueError as exc:
                print(exc, flush=True)
    except BaseException as exc:
        reason = str(exc) or type(exc).__name__
        raise
    finally:
        if session and session.meta["status"] != "complete":
            session.close(reason)
        node.destroy_node()
        if args.preview:
            cv2.destroyAllWindows()
    if session and session.meta["status"] != "complete":
        raise RuntimeError(reason)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "record"))
    parser.add_argument("--left-camera", "--camera", default="/camera/fixed_left", help="Fixed left camera topic prefix")
    parser.add_argument("--chest-camera", default="/camera/d415", help="Chest camera topic prefix")
    parser.add_argument("--left-serial", "--camera-serial", help="Fixed camera serial from its label")
    parser.add_argument("--chest-serial", help="Chest camera serial from its label")
    parser.add_argument("--transport", choices=("compressed", "raw"), default="compressed",
                        help="ROS image transport for both cameras (default: compressed color and compressedDepth)")
    parser.add_argument("--can-host", default="tidybot_openarm", help="SSH alias of the CAN NUC, or local on the NUC")
    parser.add_argument("--output", type=Path, default=Path.home() / "openarm-demos")
    parser.add_argument("--preview", action="store_true", help="Show both live views during recording on a graphical desktop")
    args = parser.parse_args()
    args.chest_camera = args.chest_camera.rstrip("/")
    args.left_camera = args.left_camera.rstrip("/")
    roots = (args.chest_camera, args.left_camera)
    if len(set(roots)) != 2 or any(not r.startswith("/") or "//" in r for r in roots):
        parser.error("Select two different absolute camera topic prefixes")
    if args.left_serial and args.left_serial == args.chest_serial:
        parser.error("Chest and left cameras cannot have the same serial")
    if args.preview and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        parser.error("--preview requires a graphical desktop")
    if args.mode == "record" and not sys.stdin.isatty():
        parser.error("Use an interactive operator terminal for recording")
    if os.environ.get("ROS_DOMAIN_ID") != "88" or os.environ.get("LAITING_CAMERA_PROFILE"):
        parser.error("Use the physical project domain 88 with the real camera")
    folder = new_directory(args.output)
    print(f"本次目錄 {folder}", flush=True)
    try:
        preflight(args.can_host, folder)
        with ExitStack() as cleanup:
            watch = MotorWatch(args.can_host)
            cleanup.callback(watch.close)
            rclpy.init(args=[])
            cleanup.callback(rclpy.try_shutdown)
            run(args, folder, watch)
    except KeyboardInterrupt:
        sys.exit("已中斷。請繼續托住手臂，將重量交回支撐。")
    except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as exc:
        sys.exit(f"停止採集：{exc}。請繼續托住手臂，將重量交回支撐。")


if __name__ == "__main__":
    main()
