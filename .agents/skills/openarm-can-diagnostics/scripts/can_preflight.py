#!/usr/bin/env python3
"""Read SocketCAN metadata and existing gateway diagnostics. Never open a CAN socket.

Exit 0: no fault in observed link metadata; 1: observed fault; 2: incomplete
evidence. None of these outcomes authorizes motion or proves motor health.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import socket
import subprocess
import time


def run(argv, timeout=6):
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        return {"argv": argv, "returncode": p.returncode,
                "stdout": p.stdout, "stderr": p.stderr}
    except FileNotFoundError:
        return {"argv": argv, "returncode": 127, "stdout": "", "stderr": "command unavailable"}
    except subprocess.TimeoutExpired:
        return {"argv": argv, "returncode": 124, "stdout": "", "stderr": "observation timed out"}


def read_text(path):
    try:
        return {"text": Path(path).read_text(), "error": None}
    except OSError as exc:
        return {"text": "", "error": str(exc)}


def snapshot(interfaces):
    result = {}
    for name in interfaces:
        raw = run(["ip", "-j", "-details", "-statistics", "link", "show", "dev", name])
        data = None
        if raw["returncode"] == 0:
            try:
                rows = json.loads(raw["stdout"])
                data = rows[0] if rows else None
            except (ValueError, IndexError):
                pass
        result[name] = {"sysfs_exists": Path("/sys/class/net", name).exists(),
                        "raw": raw, "link": data}
    return result


def classify(before, after, subscriptions, expect_idle=False):
    findings = []
    def add(level, interface, code, evidence):
        findings.append({"level": level, "interface": interface, "code": code, "evidence": evidence})
    for name, entry in after.items():
        link = entry.get("link")
        if not entry.get("sysfs_exists"):
            add("fault", name, "INTERFACE_MISSING", "No interface in this host/network namespace")
            continue
        if not link:
            add("unknown", name, "LINK_UNOBSERVABLE", entry.get("raw"))
            continue
        info = link.get("linkinfo", {})
        if info.get("info_kind") != "can":
            add("fault", name, "NOT_PHYSICAL_CAN", info.get("info_kind"))
            continue
        if "UP" not in link.get("flags", []):
            add("fault", name, "INTERFACE_DOWN", link.get("flags"))
        # SocketCAN often reports operstate UNKNOWN while the link is healthy.
        data = info.get("info_data", {})
        state = data.get("state")
        if state in ("BUS-OFF", "ERROR-PASSIVE", "ERROR-WARNING", "STOPPED", "SLEEPING"):
            add("fault", name, "CAN_STATE", state)
        elif state != "ERROR-ACTIVE":
            add("unknown", name, "CAN_STATE_UNVERIFIED", state)
        for label, field, expected in (("BITRATE", "bittiming", 1000000),
                                       ("DATA_BITRATE", "data_bittiming", 5000000)):
            actual = data.get(field, {}).get("bitrate")
            if actual is None:
                add("unknown", name, label + "_UNVERIFIED", actual)
            elif actual != expected:
                add("fault", name, label + "_MISMATCH", {"actual": actual, "expected": expected})
        modes = data.get("ctrlmode")
        if modes is None:
            add("unknown", name, "FD_UNVERIFIED", None)
        elif "FD" not in modes:
            add("fault", name, "FD_DISABLED", modes)
        previous = before.get(name, {}).get("link") or {}
        old_data = previous.get("linkinfo", {}).get("info_data", {})
        old_state = old_data.get("state")
        if old_state != state and old_state in ("BUS-OFF", "ERROR-PASSIVE", "ERROR-WARNING"):
            add("fault", name, "EARLIER_CAN_FAULT", {"before": old_state, "after": state})
        for direction in ("rx", "tx"):
            first_error = (old_data.get("berr_counter") or {}).get(direction)
            last_error = (data.get("berr_counter") or {}).get(direction)
            if isinstance(first_error, int) and isinstance(last_error, int) and last_error > first_error:
                add("fault", name, "BUS_ERROR_COUNTER_INCREASE", {"counter": direction,
                    "before": first_error, "after": last_error})
        earlier = previous.get("stats64", previous.get("stats", {}))
        latest = link.get("stats64", link.get("stats", {}))
        delta = {}
        for direction in ("rx", "tx"):
            for key in ("packets", "errors", "dropped"):
                start = earlier.get(direction, {}).get(key)
                end = latest.get(direction, {}).get(key)
                if isinstance(start, int) and isinstance(end, int):
                    value = end - start
                    delta[direction + "_" + key] = value
                    if value < 0:
                        add("unknown", name, "COUNTER_RESET", {"counter": direction + "_" + key})
                    elif key in ("errors", "dropped") and value > 0:
                        add("fault", name, "ERROR_COUNTER_INCREASE", {"counter": direction + "_" + key, "delta": value})
        # iproute2 CAN-specific statistics may be nested in info_xstats.
        old_info = previous.get("linkinfo", {})
        old_x = old_info.get("info_xstats", previous.get("xstats", {})) or {}
        new_x = info.get("info_xstats", link.get("xstats", {})) or {}
        for key in ("bus_error", "bus_off", "error_warning", "error_passive", "restarts"):
            if isinstance(old_x.get(key), int) and isinstance(new_x.get(key), int):
                difference = new_x[key] - old_x[key]
                if difference:
                    add("fault" if difference > 0 else "unknown", name, "CAN_COUNTER_CHANGE",
                        {"counter": key, "delta": difference})
        if "rx_packets" not in delta or "tx_packets" not in delta:
            add("unknown", name, "TRAFFIC_COUNTERS_UNVERIFIED", delta)
        elif delta["rx_packets"] == 0:
            add("unknown", name, "NO_RX_EVIDENCE", {"delta": delta,
                "meaning": "No replies observed; idle motors may require an existing controller to poll. Not proof of failure."})
        else:
            add("info", name, "TRAFFIC_OBSERVED", {"delta": delta,
                "meaning": "Does not identify responding motor IDs or prove all eight motors are healthy."})
        add("info", name, "ERROR_COUNTER_SNAPSHOT", data.get("berr_counter"))
    subscribers = []
    for file, record in subscriptions.items():
        if record.get("error"):
            add("unknown", None, "SUBSCRIPTIONS_UNOBSERVABLE", {"file": file, "error": record["error"]})
        else:
            for line in record.get("text", "").splitlines():
                cells = line.split()
                if cells and cells[0] in {*after.keys(), "any"} and len(cells) >= 7:
                    subscribers.append({"file": file, "row": line})
    if subscribers:
        add("fault" if expect_idle else "info", None, "EXISTING_SUBSCRIPTIONS", {
            "rows": subscribers,
            "meaning": "Receive subscriptions are not proof of competing writers; identify their owner before new bringup."})
    levels = {f["level"] for f in findings}
    code = 1 if "fault" in levels else 2 if "unknown" in levels else 0
    return {"exit_code": code, "assessment": {0: "no_observed_link_fault", 1: "observed_fault", 2: "incomplete_evidence"}[code],
            "motion_authorized": False, "motor_health_verified": False, "findings": findings}


def collect(interfaces, interval, container=None, expect_idle=False):
    before = snapshot(interfaces)
    time.sleep(interval)
    after = snapshot(interfaces)
    subscriptions = {str(p): read_text(p) for p in
                     (Path("/proc/net/can") / ("rcvlist_" + x) for x in ("all", "eff", "err", "fil", "inv", "sff"))}
    result = {"schema": 1, "host": socket.gethostname(),
              "timestamp_utc": datetime.now(timezone.utc).isoformat(), "interval_seconds": interval,
              "before": before, "after": after, "subscriptions": subscriptions,
              "processes": run(["ps", "-eo", "pid,comm"]),
              "containers": run(["docker", "ps", "--format", "{{.Names}}\t{{.Image}}\t{{.Status}}"]),
              "kernel_log": run(["dmesg", "--level=err,warn", "--since", "5 minutes ago"])}
    if container:
        result["gateway"] = {
            "inspect": run(["docker", "inspect", "--format", "{{.State.Status}} {{.Image}} {{.HostConfig.NetworkMode}}", container]),
            "logs": run(["docker", "logs", "--since", "5m", "--tail", "200", container]),
            "controllers": run(["docker", "exec", container, "openarm-test", "ros2", "control", "list_controllers"], 10),
            "hardware": run(["docker", "exec", container, "openarm-test", "ros2", "control", "list_hardware_components"], 10),
            "interfaces": run(["docker", "exec", container, "openarm-test", "ros2", "control", "list_hardware_interfaces"], 10)}
    result["summary"] = classify(before, after, subscriptions, expect_idle)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interfaces", nargs="+", default=["can0", "can1"])
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--container", help="Existing project gateway; query only, never start/restart it")
    parser.add_argument("--expect-idle", action="store_true", help="Use only BEFORE starting a new owner")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not (0.1 <= args.interval <= 10):
        parser.error("interval must be between 0.1 and 10 seconds")
    if any(not re.fullmatch(r"[A-Za-z0-9_.-]{1,15}", name) for name in args.interfaces):
        parser.error("invalid interface name")
    if args.container and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.container):
        parser.error("invalid container name")
    if args.output.exists():
        parser.error("choose a new output path to preserve earlier evidence")
    result = collect(args.interfaces, args.interval, args.container, args.expect_idle)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps({"report": str(args.output.resolve()), **result["summary"]}, indent=2))
    raise SystemExit(result["summary"]["exit_code"])


if __name__ == "__main__":
    main()
