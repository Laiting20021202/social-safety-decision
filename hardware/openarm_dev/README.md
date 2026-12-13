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
Only the old environment is published in this migration. The new NUC's original
container, image, workspace and other running experiments are retained.

## Recorded status

The [validation record](evidence/validation.json) lists measured results and the
physical checks intentionally outside this delivery. At this revision:

| Check | Result |
|---|---|
| Old/new environment comparison | Different; evidence linked above |
| Old container capture | Verified without pausing or restarting the container |
| Debian database and captured workspace stability | Verified before/after capture |
| Archive SHA-256 after transfer to the workstation | Verified |
| Credential filtering and archive/restore unit tests | Reviewed filter; nine tests passed; bounded refresh helper test also passed |
| GitHub Release publication | [Published](https://github.com/Laiting20021202/social-safety-decision/releases/tag/openarm-dev-lab-20261213); all three asset SHA-256 values match the lock |
| New NUC offline image build and restored file/symlink parity | Passed: 146,584 file hashes and 15,137 symlink targets; zero mismatches |
| Isolated ROS/native-library smoke check | Passed: Humble, NumPy 1.26.4, OpenArm/RealSense ROS packages and native libraries |
| Operator-selected chest and arm cameras acquiring RGB-D | Final probe compiled in restored environment; both selected serials passed ten advancing RGB/depth pairs after five-second warmup |
| Camera RGB format and automatic controls | Both RGB8 with 1,920-byte stride; auto exposure and auto white balance enabled |
| Probe CLI selection checks | Missing/bare serial: exit 2; help: exit 0; absent requested serial: exit 1 with no camera streams started |
| Requested chest auto exposure/white-balance test | Completed; both automatic controls enabled and five-second warmup reduced the tint |
| PCAN status-only request/reply verification | Passed: all 16 matching replies, drive state code `0` (disabled); each bus TX +8 / RX +8, zero bus errors |
| Motor health, motion and physical channel-to-arm mapping | Unverified; no enable/disable, motion or parameter-write commands issued |

[Restored files](evidence/new-files.json), [Docker isolation and preserved original](evidence/new-docker.json),
[two-camera acquisition](evidence/new-cameras.json) and the
[chest warmup repeat](evidence/new-chest-settled.json) contain the measured results.
[CAN status-query evidence](evidence/new-can-status-query.json) records the
authorized recovery and bounded request/reply test separately from passive checks.
The restored image ID begins `sha256:df229efe6a30`; its full identity is in the
Docker evidence. These JSON records retain the original acceptance instance,
`openarm-dev-lab-20261213` / `bf19e7c84275`, rather than the current resident ID.
The environment delivery was merged in
[PR #35](https://github.com/Laiting20021202/social-safety-decision/pull/35).

### Current stable deployment names

The current container is **`openarm-dev-lab`** (`7a3845b1b2c4`), and its image tag
is **`laiting-openarm-dev:lab`**. Neither local deployment name contains a date.
This lab-specific recreation uses **host networking** and `NET_RAW`, with no
`NET_ADMIN`, privileged access, device mappings or bind mounts. It still runs
only `sleep infinity`, with `ROS_DOMAIN_ID=92` and `ROS_LOCALHOST_ONLY=1`. CAN
interface configuration stays on the host; it need not be run inside this
container, where `NET_ADMIN` is absent. The image ID remains `sha256:df229efe6a30...`; seven `/tmp`
entries and `.bash_history` were preserved with matching hashes, ownership and
permissions, and the ROS/native-library smoke check passed again.

Container and host views of `can1`/`can2` matched at CAN-FD 1M/5M, with identical
errors and RX/TX counters before/after the switch. No CAN configuration or frames
were sent during this change. All 37 other containers retained their IDs, states
and start times; the original different `openarm-dev` (`ba14f9e65f1d`) remains
stopped. The dated release tag, asset checksums and historical acceptance JSON
are unchanged. Unlike the old host's privileged host-network container, this
resident does not use privileged mode. Post-switch passive checks passed for
observable metadata; kernel `dmesg` remains permission-denied.

The sole migration workspace on the new NUC is `~/laiting/openarm-dev-lab`.
Private raw test outputs have moved to `~/.local/state/openarm-dev-lab`; the
verified duplicate dated cache was removed (2,096,023,675 bytes). Restore examples
use the separate `~/.cache/openarm-dev-lab` download cache.

### Open the container and start both arms

On `tidybot_openarm_new`, open a shell in the personal lab container:

```bash
docker exec -it openarm-dev-lab bash
```

Inside the container, check that `can1` and `can2` are up:

```bash
ip -br link show type can
```

Both arm interfaces are already configured for CAN-FD at 1 Mbit/s arbitration
and 5 Mbit/s data. The chassis uses `can0`.

**The real launch enables the motors and commands a return to zero.** Before
starting, physically verify `can1` is wired to the robot's right arm and `can2` to
its left. Make sure both arms are supported, the workspace is clear, the
emergency stop is reachable, and no other controller is using the arms.

In the same container shell, run:

```bash
source /opt/ros/humble/setup.bash &&
source /root/openarm/ros2_ws/install/local_setup.bash &&
ros2 launch --launch-prefix /bin/true --launch-prefix-filter '^rviz2$' \
  openarm_bringup openarm.bimanual.launch.py \
  arm_type:=v10 use_fake_hardware:=false \
  right_can_interface:=can1 left_can_interface:=can2 \
  arm_prefix:=openarm_dev_lab
```

This starts both arms under `/openarm_dev_lab` and skips RViz on the NUC.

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
The compressed filesystem, workspace and file inventory are published as GitHub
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
following from the matching repository revision on a new destination. On the
already restored new NUC, use the existing migration container for inspection;
the restore command intentionally rejects an existing container name.

```bash
python3 hardware/openarm_dev/restore.py \
  --cache "$HOME/.cache/openarm-dev-lab" \
  --container openarm-dev-lab
docker cp hardware/openarm_dev/verify_files.py openarm-dev-lab:/tmp/verify-lab-files.py
docker cp "$HOME/.cache/openarm-dev-lab/snapshot-files.json.gz" \
  openarm-dev-lab:/tmp/snapshot-files.json.gz
docker exec openarm-dev-lab \
  python3 /tmp/verify-lab-files.py /tmp/snapshot-files.json.gz
docker cp hardware/openarm_dev/smoke.sh openarm-dev-lab:/tmp/lab-smoke.sh
docker exec openarm-dev-lab bash /tmp/lab-smoke.sh
```

The generic `restore.py --container` path runs only `sleep infinity`, with
`network=none` and no physical devices. It does not select this lab's current
host-network configuration as a general default.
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
shell is available with `docker exec -it openarm-dev-lab bash`.

This migration has not changed the default host/container of existing experiment
launchers or connected their ROS control paths to the new resident container.
Archived calibration belongs to the old robot; new camera/robot calibration and
end-to-end experiment acceptance remain separate work.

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

An initial eight-request batch per bus received no replies while motor power was
off, as subsequently confirmed by the operator. After power was restored and red
indicators appeared, the operator confirmed support/clearance and authorized one
down/up cycle of each PCAN interface, preserving CAN-FD 1M/5M. A separately
authorized repeat sent eight `0x7FF` / `0xCC` status refreshes per bus. Both buses
returned IDs `0x11` through `0x18`: **16 of 16 matching replies**, all with drive
state code `0` (disabled). Each query interval recorded TX +8 / RX +8 packets,
zero errors/drops and zero bus-error counters; both links remained `ERROR-ACTIVE`.

The [query record](evidence/new-can-status-query.json) includes the failed
power-off attempt, authorized interface recovery, packet evidence and counter
deltas. `can0` was untouched. No motor enable/disable, motion, control or parameter
write commands were issued. The final passive subscriber tables were visible and
empty; no interval traffic while the drives were idle/disabled is expected.
Kernel logs remain unreadable because of permissions. These results verify the
bounded status exchange, while overall motor health, motion readiness and
left/right wiring remain unverified.

Camera and CAN acceptance are recorded separately in
[evidence/validation.json](evidence/validation.json). Future active queries,
interface changes, controller starts/switches and arm motion require their own
current authorization and on-site support/clearance. This migration does not
transfer the source robot's physical calibration or controller wiring.

### Selected chest and arm cameras

The operator unplugged the extra cameras and identified the two live views. These
two devices are the current acceptance target, replacing the initial enumeration
target. [camera-roles.json](camera-roles.json) records their identities and the
recommended probe profile:

| Role | Model | SDK/ROS serial | USB descriptor / firmware-update ID | Firmware |
|---|---|---|---|---|
| Chest | D435 | `243522070379` | `308643022254` | `5.17.3.10` |
| Arm | D415 | `327322062928` | `411543020196` | `5.16.0.1` |

The SDK serial and USB firmware-update ID differ. The acquisition evidence maps
them through firmware-update ID and physical USB port. Use the **SDK serial** for
`enable_device`, probe selection and ROS camera serial filters; USB IDs identify
the physical device mapping and are not interchangeable with SDK serials.

The final probe was compiled inside the restored environment. Both explicitly
selected devices acquired 640×480 RGB8/Z16 at 15 Hz after five seconds of warmup,
with ten advancing color/depth frame pairs and valid depth samples each. RGB8
stride was 1,920 bytes on both; auto exposure and auto white balance were enabled.
They were tested sequentially in a separate camera environment using the archived
SDK. This confirms acquisition, not concurrent dual-camera synchronization, new extrinsics
or robot control. Those camera tests used separate explicit USB access; the
current host-network resident has SocketCAN visibility but no USB device mounts.

[camera_probe.cpp](camera_probe.cpp) now warms each selected stream for five
seconds, skips framesets that repeat either constituent frame, then seeks ten
valid pairs with a 15-second loop deadline and at most 100 attempts. The deadline
is checked between waits; each wait has a three-second timeout, so the loop is
not a strict 15-second wall-clock limit. It records RGB format, stride, active
RGB options and optional PPM/16-bit PGM previews, without option setters, device
reset or firmware updates. Missing requested serials cause failure.

When extra cameras are plugged back in, keep the explicit SDK serial allowlist.
Inside the separate camera test environment, with access only to the selected
camera USB devices, the probe can be compiled and called as follows:

```bash
g++ -std=c++17 hardware/openarm_dev/camera_probe.cpp \
  -o /tmp/openarm-camera-probe $(pkg-config --cflags --libs realsense2)
/tmp/openarm-camera-probe --serial 243522070379 --serial 327322062928
```

Each `--serial` selects one SDK device. Keep both IDs in calls made after the
extra cameras return. At least one serial is required; no arguments or bare
positional serials are rejected before opening an SDK context. Add `--output DIR`
only when private PPM/PGM preview files are wanted; omitting it writes no previews.
Preview files are not included in Git.

The final executable's CLI checks are recorded in
[validation.json](evidence/validation.json): missing selection and bare serial
arguments exited 2, help exited 0, and an absent SDK serial exited 1 without
starting either available camera stream.

The chest view initially appeared cyan/dim. Read RGB controls matched their
defaults, with auto exposure and auto white balance enabled; no option values
were set. A separate chest-only repeat after five seconds of warmup produced
RGB8 with a 1,920-byte stride and visibly reduced the tint. See the
[settled acquisition](evidence/new-chest-settled.json) and
[RGB option readback](evidence/chest-rgb-options.json). The operator requested the
automatic-control test, which is complete. Absolute color calibration was not
performed; a neutral-reference color study is outside this migration's acceptance.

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
        Release["Published Release / pinned archives and file inventory"]
    end
    Capture -->|"rootfs.tar.gz / workspace.tar.gz / snapshot-files.json.gz"| Release
    Capture -->|"hashes and provenance"| Git
    subgraph New["New NUC / tidybot_openarm_new"]
        Workspace["~/laiting/openarm-dev-lab / sole migration workspace"]
        Cache["~/.cache/openarm-dev-lab / verified release downloads"]
        Restore["restore.py / checksum verification / offline Docker build"]
        Default["Generic restore default / network none / no devices / sleep only"]
        Resident["openarm-dev-lab / host network / NET_RAW / no NET_ADMIN<br/>domain 92 / localhost only / sleep only"]
        Verify["Original file parity and repeated ROS/native smoke / passed"]
        PCAN["PCAN can1 and can2 / CAN-FD 1M and 5M"]
        Passive["Host passive check / empty receiver tables / kernel logs unavailable"]
        Query["Prior authorized host status-only query / eight refreshes per bus"]
        USB["Chest D435 / SDK 243522070379 and arm D415 / SDK 327322062928"]
        Camera["Separate camera_probe.cpp / selected USB / sequential RGB-D passed"]
        Color["Chest / auto exposure and white balance / five-second warmup tested"]
        Workspace -->|"restore.py and snapshot.lock.json"| Restore
        Cache -->|"SHA-256 checked archives"| Restore
        Restore -->|"generic isolated container"| Default
        Default -.->|"lab-specific recreation / same image ID / tmp and history preserved"| Resident
        Default -->|"original file and software checks"| Verify
        Resident -->|"repeated native smoke / no CAN traffic"| Verify
        PCAN -->|"shared host network namespace / passive ip link reads"| Resident
        PCAN -->|"SocketCAN state and passive counters"| Passive
        Query -->|"0x7FF and 0xCC / CAN-FD 1M and 5M"| PCAN
        PCAN -->|"0x11 through 0x18 / 16 matching replies / disabled state 0"| Query
        Query -->|"new-can-status-query.json / TX +8 and RX +8 per bus / zero errors"| Git
        USB -.->|"librealsense2 / separate explicit USB access"| Camera
        Camera -->|"RGB8 and active option readback"| Color
    end
    Git -->|"restore code and snapshot.lock.json"| Workspace
    Release -->|"HTTPS / immutable archive hashes"| Cache
```

## Verification and recovery

Run the nine archive/restore boundary and credential-filter tests with:

```bash
python3 -m unittest discover -s hardware/openarm_dev -p 'test_*.py' -v
```

The bounded refresh helper test also passed. It uses local datagram socket pairs
to check refresh payloads, matching disabled-drive replies and rejection of
missing/unexpected state feedback; it does not connect to a CAN interface:

```bash
PYTHONPATH=hardware/retail_grasp:.agents/skills/openarm-can-diagnostics/scripts \
  python3 -m unittest \
  test_startup.StartupTests.test_only_refresh_frames_and_matching_disabled_replies -v
```

The capture does not pause, restart, reconfigure or launch controllers in the
source container. The destination uses the distinct image tag
`laiting-openarm-dev:lab` and container name `openarm-dev-lab`.
Keep the lock and matching repository revision so the same release archives can
be downloaded and checked again. The live capture is not a backup of process
memory, omitted data or the destination's pre-existing environment.

To retire this lab deployment, stop/remove only its named container and
remove only the migration image after checking that it is unused. Do not remove
or stop the new host's pre-existing containers as part of rollback. Working-tree
recovery is recorded separately in the repository-root [HANDOFF.md](../../HANDOFF.md).
