"""Install the workstation image if needed and print its immutable ID on the NUC."""
import json
import re
import shlex
import subprocess
import sys


def inspect_image(ref, remote=()):
    command = ['docker', 'image', 'inspect', '--', ref]
    if remote:
        command = [*remote, shlex.join(command)]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        if result.returncode == 1 and any(msg in result.stderr for msg in ('No such image:', 'No such object:')):
            return None
        raise RuntimeError(result.stderr.strip() or f'image inspection failed for {ref}')
    image, = json.loads(result.stdout)
    if not re.fullmatch(r'sha256:[0-9a-f]{64}', image['Id']):
        raise ValueError(f'invalid Docker image ID for {ref}')
    return image


def contents(image):
    # Classic Docker reports a config ID; containerd may report a manifest or index ID.
    # The runtime config and the ordered uncompressed layer digests survive export/import.
    return (image['Os'], image['Architecture'], image.get('Variant'), image.get('OsVersion'),
            image.get('OsFeatures'), image['Config'], image['RootFS'])


def ensure_image(ref, remote):
    source = inspect_image(ref)
    if source is None:
        raise RuntimeError(f'workstation image unavailable: {ref}')
    source_id = source['Id']
    tags = source.get('RepoTags') or []
    # Save a named tag so docker load can locate even an originally untagged image.
    transfer_tag = next((tag for tag in tags if tag in (ref, ref + ':latest')), None)
    if transfer_tag is None:
        transfer_tag = tags[0] if tags else 'laiting-openarm-transfer:' + source_id.split(':')[1]
    expected = contents(source)
    for candidate in dict.fromkeys((ref, transfer_tag, source_id)):
        found = inspect_image(candidate, remote)
        if found is not None and contents(found) == expected:
            return found['Id']

    if not tags:
        subprocess.run(['docker', 'image', 'tag', source_id, transfer_tag], check=True)
    print(f'正在傳輸 Docker 映像 {transfer_tag} 到 NUC，首次傳輸可能需要數分鐘。', file=sys.stderr, flush=True)
    subprocess.run(
        ['bash', '-o', 'pipefail', '-c',
         'ref=$1; shift; docker image save "$ref" | gzip -1 | "$@" "docker image load"',
         'openarm-image-transfer', transfer_tag, *remote],
        stdout=sys.stderr, check=True)
    loaded = inspect_image(transfer_tag, remote)
    if loaded is None or contents(loaded) != expected:
        raise RuntimeError(f'NUC image configuration or layers differ after transfer: {transfer_tag}')
    return loaded['Id']


if __name__ == '__main__':
    try:
        print(ensure_image(sys.argv[1], sys.argv[2:]))
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(f'OpenArm image setup failed: {error}')
