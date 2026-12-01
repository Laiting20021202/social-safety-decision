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

from dataset import MAX_GAP_NS, NEXT, VIEWS, Session, new_directory, review, tile, write_json
from observe import CAMERA_SLOP, SLOP, MotorWatch, Observer, preflight


class InputWindow:
    def __init__(self):
        self.start = self.last_arrival = self.last_stamp = None
        self.count = self.max_gap_ns = self.max_skew_ns = 0

    def add(self, stamps):
        now = time.monotonic()
        stamp = stamps["left_rgb_ns"]
        gap = stamp - self.last_stamp if self.last_stamp is not None else 0
        if (self.start is None or (now - self.last_arrival) * 1e9 > MAX_GAP_NS
                or not 0 < gap <= MAX_GAP_NS):
            self.start = now
            self.count = self.max_gap_ns = self.max_skew_ns = 0
        else:
            self.max_gap_ns = max(self.max_gap_ns, gap)
        self.last_stamp, self.last_arrival = stamp, now
        self.count += 1
        self.max_skew_ns = max(self.max_skew_ns, max(stamps.values()) - min(stamps.values()))

    def report(self):
        return dict(synchronized_frames=self.count, duration_s=self.last_arrival - self.start,
                    max_capture_gap_ms=self.max_gap_ns / 1e6, max_tuple_skew_ms=self.max_skew_ns / 1e6,
                    disabled_motors=16)


# Shared optical-Z scale for the two D415s. Sensor archives keep their original uint16 mm.
DEPTH_NEAR_MM, DEPTH_FAR_MM = 160, 1500


def rgbd_preview(views):
    colors, depths = [], []
    for name in VIEWS:
        bgr, z, _ = views[name]
        y, x = z.shape[0] // 2, z.shape[1] // 2
        sample = z[max(0, y-3):y+4, max(0, x-3):x+4]
        valid = sample[sample > 0]
        reading = f"{np.median(valid) / 1000:.3f} m" if valid.size else "no depth"
        index = np.clip((z.astype(np.float32) - DEPTH_NEAR_MM) * 255 / (DEPTH_FAR_MM - DEPTH_NEAR_MM),
                        0, 255).astype(np.uint8)
        depth = cv2.applyColorMap(index, cv2.COLORMAP_VIRIDIS)
        depth[z == 0] = 0
        rgb = bgr.copy()
        for image in (rgb, depth):
            cv2.drawMarker(image, (x, y), (255, 255, 255), cv2.MARKER_CROSS, 13, 1, cv2.LINE_AA)
        colors.append(tile(rgb, name + " RGB", 480, 291))
        depths.append(tile(depth, f"{name} aligned depth  |  center Z {reading}", 480, 291))
    legend = np.full((30, 960, 3), 22, np.uint8)
    gradient = np.linspace(0, 255, 200).astype(np.uint8)[None, :]
    legend[8:22, 66:266] = cv2.applyColorMap(gradient, cv2.COLORMAP_VIRIDIS)
    for text, x in (("0.16 m", 7), ("1.50 m", 274), ("Black: no depth   |   Center: median of 7 x 7 pixels", 405)):
        cv2.putText(legend, text, (x, 21), cv2.FONT_HERSHEY_SIMPLEX, .47, (238, 238, 238), 1, cv2.LINE_AA)
    return np.vstack([np.hstack(colors), np.hstack(depths), legend])


def preview_status(image, session, supported):
    if not supported:
        text = "PREVIEW ONLY | In the terminal: type SUPPORTED and press Enter"
        color = (95, 205, 255)
    elif session.continuous:
        frames = session.meta['frames']
        text = (f"REC | One continuous three-bag run | {frames} frames saved | Enter after final withdrawal"
                if frames else "STARTING | Waiting for the first synchronized frame")
        color = (135, 238, 150)
    elif session.stream is None:
        text = "READY | 0 frames saved | Press Enter in the terminal before moving"
        color = (95, 205, 255)
    else:
        bag = min(session.meta["completed_bags"] + 1, 3)
        next_action = {"start": "start approach", "grasp": "grasp secured",
                       "place": "placed and released", "done": "arm withdrawn"}[NEXT[session.phase]]
        text = f"REC | Bag {bag}/3 | {session.meta['frames']} frames saved | Next Enter: {next_action}"
        color = (135, 238, 150)
    output = cv2.copyMakeBorder(image, 31, 0, 0, 0, cv2.BORDER_CONSTANT, value=(24, 27, 30))
    cv2.putText(output, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .55, color, 1, cv2.LINE_AA)
    return output


def run(args, folder, watch, show_preview=None):
    cameras = dict(chest=args.chest_camera, left=args.left_camera)
    serials = dict(chest=args.chest_serial, left=args.left_serial)
    session = (Session(folder, cameras, serials, continuous=not args.per_bag_marks)
               if args.mode == "record" else None)
    ready = supported = False
    last_image = displayed_image = None
    last_preview_at = 0.
    check = InputWindow() if args.mode == "check" else None
    waiting_for_sync = False
    final_mark = None
    reason = "interrupted"

    def raw_joints(stamp, state):
        if supported and node.inventory_ready() and watch.ready():
            session.record_joints(stamp, state)

    def sample(stamps, motion, views):
        nonlocal last_image, last_preview_at, final_mark
        if not node.inventory_ready() or not watch.ready():
            return
        now = time.monotonic()
        if check is not None:
            check.add(stamps)
        if last_image is None or (args.preview and now - last_preview_at >= .17):
            last_preview_at = now
            last_image = rgbd_preview(views)
        if ready and supported:
            bag = session.meta["completed_bags"] + 1
            mark = session.capture(stamps, motion, views)
            if mark == "start" and session.continuous:
                print("REC 已開始寫入雙鏡與關節。請連續完成三包，最後一包放穩並退手後按一次 Enter。", flush=True)
            elif mark == "done":
                attempt = session.meta["attempts"][-1]
                result = "已收錄" if attempt["status"] == "accepted" else "需要重錄 " + attempt["reason"]
                print(f"第 {bag} 包{result}", flush=True)
            if mark in ("done", "finish") and session.meta["completed_bags"] == 3:
                final_mark = time.monotonic(), max(stamps.values())
            elif mark and not session.continuous:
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
                if supported:
                    raise RuntimeError("Lost synchronized camera or encoder feedback")
                if ready and not waiting_for_sync:
                    print("等待新的雙鏡與編碼器同步資料。訊號恢復後才能開始。", flush=True)
                    waiting_for_sync = True
                if ready and select.select([sys.stdin], [], [], 0)[0]:
                    line = sys.stdin.readline()
                    if not line or line.strip().lower() == "quit":
                        reason = "operator ended the session"
                        break
                if time.monotonic() - node.last_sample > 12:
                    raise RuntimeError("No synchronized camera or encoder feedback for 12 seconds")
                continue
            if waiting_for_sync:
                waiting_for_sync = False
                print("同步資料已恢復。確認現場支撐後可輸入 SUPPORTED。", flush=True)
            if not ready:
                if check is not None:
                    metrics = check.report()
                    if check.count < 8 or metrics["duration_s"] < args.check_seconds:
                        if time.monotonic() - node.started > args.check_seconds + 18:
                            raise RuntimeError("Synchronized input did not remain continuous during the check")
                        continue
                    write_json(folder / "readiness.json", metrics)
                    print(f"連續 {metrics['duration_s']:.1f} 秒，共 {check.count} 組同步資料，"
                          f"最大影格間隔 {metrics['max_capture_gap_ms']:.1f} ms。", flush=True)
                preview = folder / "preview.jpg"
                if not cv2.imwrite(str(preview), last_image):
                    raise OSError("Could not save camera preview")
                print("收到雙機位、雙臂空間姿態、關節及 16 個馬達的未使能回報。雙鏡預覽",
                      Path(getattr(args, 'local_folder', folder)) / preview.name, flush=True)
                if args.mode == "check":
                    return
                ready = True
                (folder / "robot.urdf").write_bytes(node.model_xml.encode())
                session.meta["robot_description_sha256"] = node.model_hash
                session.save()
                print("請確認胸口和固定左側是兩個正確機位，能看到右爪、三包和擺放位置。現場支撐已承重、"
                      "已確認可手帶與操作夾爪、有人可及實體急停時，輸入 SUPPORTED。", flush=True)
            if args.preview and displayed_image is not last_image:
                annotated = preview_status(last_image, session, supported)
                if show_preview is None:
                    cv2.imshow("OpenArm - chest and fixed left", annotated)
                    cv2.waitKey(1)
                else:
                    show_preview(annotated)
                displayed_image = last_image
            if final_mark is not None:
                requested, last_frame = final_mark
                if time.monotonic() - requested > 2:
                    raise RuntimeError("Missing final controller or motor-state confirmation")
                if node.inventory_requested <= requested or not watch.confirmed_after(last_frame):
                    continue
                session.close()
                review(folder)
                print("三包示範已完成", getattr(args, "local_folder", folder), flush=True)
                return
            if session.continuous and session.pending and session.pending[0] == "finish":
                continue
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
                    if session.continuous:
                        session.command("start", session.meta["onsite_support_confirmed_ns"])
                        print("正在開始整段錄製，請等終端顯示 REC 再帶動第一包。", flush=True)
                    else:
                        print("第 1 包。每包依序按 Enter 四次：開始接近、已夾住、已放開、已退手。"
                              "可輸入 redo 重錄本包，quit 結束。", flush=True)
                continue
            if cmd.lower() == "redo" and not session.continuous:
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
        if args.preview and show_preview is None:
            cv2.destroyAllWindows()
    if session and session.meta["status"] != "complete":
        raise RuntimeError(reason)


def capture(args, folder, can_host, show_preview=None):
    cv2.setNumThreads(1)
    with ExitStack() as cleanup:
        watch = MotorWatch(can_host)
        cleanup.callback(watch.close)
        rclpy.init(args=[])
        cleanup.callback(rclpy.try_shutdown)
        run(args, folder, watch, show_preview)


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
    parser.add_argument("--per-bag-marks", action="store_true", help="Use the legacy four operator marks per bag")
    parser.add_argument("--check-seconds", type=int, default=2, help="Seconds of continuous input for check")
    args = parser.parse_args()
    if args.check_seconds < 1:
        parser.error("--check-seconds must be positive")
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
        if args.can_host == 'tidybot_openarm':
            from site_capture import acquire
            acquire(args, folder)
        else:
            capture(args, folder, args.can_host)
    except KeyboardInterrupt:
        sys.exit("已中斷。請繼續托住手臂，將重量交回支撐。")
    except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as exc:
        sys.exit(f"停止採集：{exc}。請繼續托住手臂，將重量交回支撐。")


if __name__ == "__main__":
    main()
