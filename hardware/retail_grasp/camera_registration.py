"""Fit a chest D415-to-base transform from surveyed point pairs. Works offline."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


CAMERAS = {'chest': ('camera1', '319522065801'), 'left': ('fixed_left', '241222061342')}


def fit_registration(survey):
    if (survey.get('parent') != 'openarm_body_link0' or not any(
            (survey.get('serial'), survey.get('frame')) == (serial, name+'_color_optical_frame')
            for name, serial in CAMERAS.values())):
        raise ValueError('expected a registered site D415 color optical frame and the robot base')
    pairs = {}
    for role, count in (('fit', 4), ('holdout', 3)):
        samples = survey[role]
        points = np.array([[item['camera_m'], item['base_m']] for item in samples], dtype=float)
        if points.shape != (len(samples), 2, 3) or len(samples) < count or not np.isfinite(points).all():
            raise ValueError(f'{role} requires at least {count} finite measured point pairs in metres')
        for group in points.transpose(1, 0, 2):
            if np.linalg.svd(group - group.mean(axis=0), compute_uv=False)[1] < .045:
                raise ValueError(f'{role} landmarks must span the work area in two dimensions')
        pairs[role] = points
    all_points = np.concatenate(list(pairs.values()))
    for group in all_points.transpose(1, 0, 2):
        distances = np.linalg.norm(group[:, None] - group, axis=2)
        if np.any(distances[np.triu_indices(len(group), 1)] < .005):
            raise ValueError('each fit and holdout measurement must use a distinct landmark')
    source, target = pairs['fit'].transpose(1, 0, 2)
    rotation, _ = Rotation.align_vectors(target - target.mean(axis=0), source - source.mean(axis=0))
    translation = target.mean(axis=0) - rotation.apply(source.mean(axis=0))
    residual = np.linalg.norm(rotation.apply(all_points[:, 0]) + translation - all_points[:, 1], axis=1)
    worst = float(residual.max())
    if worst > .015:
        raise ValueError(f'survey error {worst * 1000:.1f} mm exceeds 15 mm')
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = rotation.as_matrix(), translation
    return dict(serial=survey['serial'], frame=survey['frame'], parent=survey['parent'],
                base_from_camera=transform.tolist(), fit_count=len(source), holdout_count=len(pairs['holdout']),
                max_error_m=worst, holdout_errors_m=residual[len(source):].tolist())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('survey', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    raw = args.survey.read_bytes()
    result = fit_registration(json.loads(raw))
    result['survey_sha256'] = hashlib.sha256(raw).hexdigest()
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(f"{args.output}  maximum fit/holdout error {result['max_error_m'] * 1000:.1f} mm")
