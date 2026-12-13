# Archived lab `openarm-dev`

This preserves the software from the lab's existing container, created by another
lab member, for experiments on `tidybot_openarm_new`. It is not a new upstream
OpenArm distribution. The original source is
[`hrc-pme/openarm_dev`](https://github.com/hrc-pme/openarm_dev), based on commit
`3eaa3361d84866394ff5fa9865514aed80af4833`, with the site's later modifications.
The original image does not name an author. Upstream package licenses are retained
inside the archives. The lab [Dockerfile](upstream/dockerfile.openarm)
and [Compose file](upstream/docker-compose.openarm.yml) are reference material.

## Why the two existing containers cannot share one identity

Inspected on December 13, 2026, before any deployment:

| Item | Old NUC | New NUC's existing, stopped container |
|---|---|---|
| SSH alias | `tidybot_openarm` | `tidybot_openarm_new` |
| Hostname | `hrclab-NUC15CRSU9` | `hrc631-NUC` |
| Container ID prefix | `4e12ec358174` | `ba14f9e65f1d` |
| Original image ID prefix | `791bc885fabe` | `260276ac91c8` |
| Original image size | 1,286,784,226 bytes | 5,938,238,004 bytes |
| Installed Debian packages | 1,890 | 1,858 |
| `ros-humble-controller-manager` | `2.54.0-1jammy.20260505.181842` | `2.54.4-1jammy.20261110.114722` |
| `ros-humble-moveit-ros-move-group` | `2.5.9-1jammy.20260505.192337` | `2.5.10-1jammy.20261110.143145` |

Image Config and ordered RootFS layers differ. Among common Debian packages,
563 versions differ; 33 packages exist only in the old container and one only in
the new container. The compared source/configuration roots have 24 changed common
files, including CAN code, URDF, gains and MoveIt settings. Startup file hashes
also differ. [Full comparison](evidence/old-vs-new.json) ·
[Old package versions](evidence/old-dpkg.tsv) · [New package versions](evidence/new-dpkg.tsv).
Only the old environment is selected for publication in this migration. The new
NUC's original container, image, workspace and other running experiments are retained.

## Recorded status

The [validation record](evidence/validation.json) distinguishes measured results
from pending acceptance. At this revision:

| Check | Result |
|---|---|
| Old/new environment comparison | Different; evidence linked above |
| Old container capture | Verified without pausing or restarting the container |
| Debian database and captured workspace stability | Verified before/after capture |
| Archive SHA-256 after transfer to the workstation | Verified |
| Credential filtering and archive/restore unit tests | Reviewed filter; nine tests passed |
| GitHub Release publication | Pending |
| New NUC offline image build and restored file/symlink parity | Pending |
| Isolated ROS/native-library smoke check | Pending |
| Three expected D435 cameras acquiring RGB-D | Pending; USB enumeration only |
| PCAN motor communication and physical channel-to-arm mapping | Unverified; passive configuration evidence only |

## What the snapshot preserves

The original tag alone is insufficient: the running container has about 60 GB of
writable content. Its `/root/openarm` is a separate bind mount. The capture saves
the installed filesystem and a selected workspace archive, including native
compiled libraries, their source and install symlinks. The container uses Ubuntu
22.04, ROS 2 Humble, MoveIt, ros2_control and the lab RealSense SDK. The original
Dockerfile declares `LIBREALSENSE_VERSION=2.56.1`; the installed library is checked
separately because the running container may have later changes. The source SDK
reported API version `25601` (2.56.1) during this capture. Python's system
environment does not include `pyrealsense2`; the native SDK and ROS driver are the
camera interfaces preserved here.

`snapshot.py` runs `docker export` without pausing, restarting or changing the
source container. It separately captures the bind-mounted workspace. It verifies
that the Debian database stays unchanged and that every archived regular workspace
file still matches its captured hash. This is a live filesystem capture, not a
snapshot of process memory or an atomic filesystem checkpoint.

Credential directories, shell history, editor/agent state, runtime logs, recordings,
datasets and the 233 GB source Git database are excluded. The exact roots and file
hashes are recorded in the capture inventory. The source equipment retains those
excluded files. Camera calibration files included in the source archive describe
the old robot and require fresh validation on the new robot. No firmware is flashed.

The archive filter scans file content for private keys and recognizable credential
formats; it refuses unreviewed matches. Two unchanged Ubuntu package files contain
public test keys (GnuTLS self-tests and Tornado TLS tests). Their exact SHA-256
values are allowlisted only after matching installed package checksums; any change
requires review. The published image is rebuilt from the
filtered filesystem using `FROM scratch`, so omitted credentials cannot survive
in an older image layer. No credentials or raw container archives go into Git.
The compressed filesystem, workspace and file inventory are prepared as GitHub
Release assets, pinned by SHA-256 in [snapshot.lock.json](snapshot.lock.json):

| Artifact | Compressed bytes | Captured entries |
|---|---:|---|
| `rootfs.tar.gz` | 1,788,131,187 | 139,888 regular archive entries; 146 hard-link paths; 14,576 symlinks |
| `workspace.tar.gz` | 301,249,082 | 6,553 regular archive entries; 561 symlinks |
| `snapshot-files.json.gz` | 6,642,608 | File hashes, hard-link file paths, symlink targets and capture inventory |

The lock is the authoritative source for full SHA-256 values, release URLs and
the image tag. These are filtered software archives; excluded runtime state is
not part of their restoration contract. The original Dockerfile uses mutable apt/Git
inputs, so rebuilding that file today does not reproduce the archived package set.
The selected source workspace had no multiply linked files. The filesystem
inventory also records content hashes for preserved hard-link paths, so these
paths take part in the restored-file comparison.

## Restore

Requirements: an amd64 Linux Docker host, Python 3, GitHub access for the initial
download, and enough free space for the compressed archives and extracted image.
The image build itself is offline. Use a dedicated cache directory. Run the
following from the matching repository revision after the release assets are
published; publication and new-host acceptance are still pending in the status
record above.

```bash
python3 hardware/openarm_dev/restore.py \
  --cache "$HOME/laiting/openarm-dev-20261213/artifacts" \
  --container openarm-dev-lab-20261213
docker cp hardware/openarm_dev/verify_files.py openarm-dev-lab-20261213:/tmp/verify-lab-files.py
docker cp "$HOME/laiting/openarm-dev-20261213/artifacts/snapshot-files.json.gz" \
  openarm-dev-lab-20261213:/tmp/snapshot-files.json.gz
docker exec openarm-dev-lab-20261213 \
  python3 /tmp/verify-lab-files.py /tmp/snapshot-files.json.gz
docker cp hardware/openarm_dev/smoke.sh openarm-dev-lab-20261213:/tmp/lab-smoke.sh
docker exec openarm-dev-lab-20261213 bash /tmp/lab-smoke.sh
```

The new container runs only `sleep infinity`, with no network or physical devices.
It does not launch ROS nodes, claim CAN, start cameras or replace `openarm-dev`.
An existing container name is rejected. A different image under the chosen tag is
also rejected. Omit `--container` to build the image only. `--download-only` verifies
and caches the release files without building. Keep the lock file with the code
revision used to restore it.

[verify_files.py](verify_files.py) compares the restored regular-file bytes and
symlink targets with the captured index. Docker supplies `/etc/hosts`,
`/etc/hostname` and `/etc/resolv.conf` at container creation, so these three files
are explicitly excluded from file parity. [smoke.sh](smoke.sh) imports ROS and
NumPy, locates the OpenArm/RealSense ROS packages and loads the native libraries.
It does not open a camera or a motor connection. After these checks, an interactive
shell is available with `docker exec -it openarm-dev-lab-20261213 bash`.

## New NUC hardware acceptance

The new NUC runs Ubuntu 24.04 on the host; the preserved container remains Ubuntu
22.04. Before granting hardware access, repeat the passive collector on that host:

```bash
python3 .agents/skills/openarm-can-diagnostics/scripts/can_preflight.py \
  --interfaces can1 can2 --output /tmp/openarm-new-can-preflight.json
```

The observed PCAN-USB Pro FD channels are **`can1` (channel 0) and `can2` (channel
1)**, both configured for CAN-FD 1 Mbit/s arbitration and 5 Mbit/s data. New NUC
`can0` is a separate CANivore drivetrain adapter. The old launch defaults of right
`can0` / left `can1` must not be used unchanged. Channel-to-arm wiring still needs
an attended check; adapter channel numbers alone do not establish left/right.

Both PCAN channels had zero traffic and zero reported errors during the initial
observation. The SocketCAN subscriber tables were unavailable, so motor feedback,
control ownership and firmware health are not established by that observation.
The new host exposes three D435 cameras. USB enumeration alone does not establish
successful RGB-D acquisition. Camera and CAN acceptance results are recorded in
[evidence/validation.json](evidence/validation.json) when measured.

[camera_probe.cpp](camera_probe.cpp) is the separate camera acceptance probe. It
requests 640×480 RGB8/Z16 at 15 Hz and checks ten advancing RGB/depth frame pairs
with nonzero depth samples per enumerated camera, without device reset or firmware
update. Acceptance must also compare the observed serials/count against all three
expected D435 devices: success for the devices present does not prove that a
missing camera works. Camera access belongs to this separate, non-disruptive test;
the resident restore container remains isolated from USB and CAN.

Active CAN queries, interface changes, controller starts/switches and arm motion
require current on-site support and clearance. This deployment does not transfer
the source robot's physical calibration or authorize those actions.

## Snapshot and deployment flow

```mermaid
flowchart LR
    subgraph Old["Old NUC / tidybot_openarm"]
        Container["openarm-dev / 4e12ec358174"]
        Bind["Lab bind workspace / root/openarm"]
        Capture["Non-pausing export / credential filter / source hash checks"]
        Container -->|"docker export / installed filesystem"| Capture
        Bind -->|"selected source and compiled install"| Capture
    end
    subgraph GitHub["GitHub / social-safety-decision"]
        Git["Git / lock, Dockerfile, restore.py, attribution and evidence"]
        Release["Release / pinned archives and file inventory / publication pending"]
    end
    Capture -->|"rootfs.tar.gz / workspace.tar.gz / snapshot-files.json.gz"| Release
    Capture -->|"hashes and provenance"| Git
    subgraph New["New NUC / tidybot_openarm_new"]
        Restore["restore.py / checksum verification / offline Docker build"]
        Isolated["Planned openarm-dev-lab-20261213 / network none / no devices"]
        Verify["verify_files.py and smoke.sh / pending acceptance"]
        PCAN["PCAN can1 and can2 / CAN-FD 1M and 5M"]
        Passive["Host can_preflight.py / read-only / motor feedback unverified"]
        USB["Three D435 devices / USB"]
        Camera["Separate camera_probe.cpp test / RGB-D acceptance pending"]
        Restore -->|"isolated sleep-only container"| Isolated
        Isolated -->|"docker exec / no hardware access"| Verify
        PCAN -->|"SocketCAN state and passive counters"| Passive
        USB -.->|"librealsense2 / separate explicit USB access"| Camera
    end
    Git -->|"restore code and snapshot.lock.json"| Restore
    Release -->|"HTTPS / immutable archive hashes"| Restore
```

## Verification and recovery

Run the archive boundary and credential-filter tests with:

```bash
python3 -m unittest discover -s hardware/openarm_dev -p 'test_*.py' -v
```

The capture does not pause, restart, reconfigure or launch controllers in the
source container. The destination uses the distinct image tag
`laiting-openarm-dev:lab-20261213` and container name `openarm-dev-lab-20261213`.
Keep the lock and matching repository revision so the same release archives can
be downloaded and checked again. The live capture is not a backup of process
memory, omitted data or the destination's pre-existing environment.

To retire this isolated deployment, stop/remove only its named container and
remove only the migration image after checking that it is unused. Do not remove
or stop the new host's pre-existing containers as part of rollback. Working-tree
recovery is recorded separately in the repository-root [HANDOFF.md](../../HANDOFF.md).
