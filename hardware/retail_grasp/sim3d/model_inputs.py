"""Display the exact JPEG packets used for a dual model exposure, not live RGB."""

import hashlib

import cv2
import numpy as np
from sim3d.bridge import jpeg


def panels(sample, decision):
    sources = decision.get("camera_sources", [])
    if len(sources) != 2 or [v["camera_id"] for v in sources] != ["chest", "wrist"]:
        raise ValueError("Missing ordered dual model inputs")
    if int(sample["tick"]) != decision["tick"]:
        raise ValueError("Model input tick differs from decision")
    receipts = decision.get("stereo_worker_sources")
    if receipts is not None and (
        len(receipts) != 2
        or any(
            any(a[k] != b[k] for k in ("camera_id", "stamp_ns", "rgb_sha256"))
            for a, b in zip(sources, receipts)
        )
    ):
        raise ValueError("Model worker receipt differs from source")
    temporal = decision.get("temporal_decoder", {})
    if temporal.get("processed") and (
        len(temporal["views"]) != 2
        or any(
            any(a[k] != b[k] for k in ("camera_id", "stamp_ns", "rgb_sha256"))
            for a, b in zip(sources, temporal["views"])
        )
    ):
        raise ValueError("Temporal decoder receipt differs from source")
    result = []
    for index, (name, key) in enumerate((("chest", "rgb"), ("wrist", "wrist_rgb"))):
        packet = jpeg(sample[key])
        sha = hashlib.sha256(packet.tobytes()).hexdigest()
        source = sources[index]
        if (
            sha != source["rgb_sha256"]
            or int(sample["camera_stamps_ns"][index]) != source["stamp_ns"]
        ):
            raise ValueError("Displayed RGB differs from actual model input")
        rgb = cv2.imdecode(packet, cv2.IMREAD_COLOR)
        if rgb is None:
            raise ValueError("Unreadable model JPEG")
        canvas = np.full((470, 640, 3), (28, 32, 36), np.uint8)
        canvas[48:408] = rgb
        lines = [
            (f"MODEL INPUT / {name.upper()} / PAIR {decision['seq']:03d}", 28),
            (f"tick {decision['tick']} | SHA256 {sha[:16]}", 432),
            (f"{source['stamp_ns']} ns | paired chest + wrist", 457),
        ]
        if temporal.get("processed"):
            seq = temporal["sequence"]
            memory = "REUSED" if seq["memory_reused"] else "RESET"
            lines[-1] = (
                f"Temporal memory {memory} | head {temporal['model']['head_sha256'][:12]}",
                457,
            )
        for text, y in lines:
            cv2.putText(
                canvas,
                text,
                (10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60,
                (230, 235, 240),
                1,
                cv2.LINE_AA,
            )
        result.append(canvas)
    return result
