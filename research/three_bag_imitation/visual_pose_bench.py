"""Paired camera intervention at one encoder pose. No physical stocking score."""
import json

import numpy as np
from scipy.spatial.transform import Rotation

from rollout import observed_seat, observed_slot
from study_control import GeometryExchange
from visual_pouch import FilmObserver, PouchPose, UnseenPouch, pose_error


def evaluate(trial, directory, exchange, route_file, hz):
    route = json.loads(route_file.read_text())["packets"][0]
    waypoint = next(seg for seg in route["segments"] if seg["name"]=="carry")
    q = np.asarray(waypoint["q"][-1])
    tcp = trial.arm.fk(q)
    measured = PouchPose(np.array(route["feed_center_m"]),np.array(route["feed_rotation"]))
    expected = PouchPose.from_matrix(tcp @ np.linalg.solve(route["precision"]["pickup"],measured.matrix()))
    target = observed_slot(trial.dest[0],[])
    def command(pose):
        def surface(_):
            return (pose.boundary(),pose.center,pose.rotation,np.array([1.,0.,0.]),
                    trial.fixture["board_x_m"], trial.fixture["deck_z_m"], trial.fixture["board_x_m"])
        _, path = observed_seat(trial.arm,q,surface,target,0,trial.release_model)
        return PouchPose.from_matrix(trial.arm.fk(path[-1]))
    nominal = command(expected)
    observer, temporal = FilmObserver(), GeometryExchange(exchange)
    # All images use the same fixed encoder reading and the same shelf goal.
    # The pose intervention is part of the renderer and the scoring label only.
    cases = [(0,0,0), (12,0,0),(-12,0,0),(0,10,12),(0,-10,-12),
             (9,-7,10),(-9,7,-10),(15,5,-8),(-15,-5,8)]
    measurements=[]
    from soft_packet import CENTRES
    from isaacsim.core.utils.types import ArticulationAction
    # The benchmark manipulates the visible film only. The physical free-body
    # stocking trial separately evaluates gravity, load, and release. Keeping
    # the collider off the robot makes the unperturbed case an exact control.
    trial.packets[0].asset.release_at(np.array([3.2,0.,.06]), Rotation.identity())
    trial.q[trial.ri],trial.q[trial.grip]=q,.006
    trial.robot.apply_action(ArticulationAction(joint_positions=trial.q))
    for idx,(yaw, roll, height_mm) in enumerate(cases):
        truth = PouchPose(expected.center+[0.,0.,height_mm*.001],
                          Rotation.from_euler("zy",[yaw,roll],degrees=True).as_matrix() @ expected.rotation)
        # Reset the seven simulation bands to the intervention between cases.
        # No commanded arm endpoint is written back to the simulated object.
        centers = truth.center + CENTRES[:,None]*truth.rotation[:,2]
        rotations = np.repeat(truth.rotation[None],len(centers),axis=0)
        for frame in range(22):
            trial.world.step(render=False)
            trial.robot.set_joint_positions(trial.q)
            trial.robot.set_joint_velocities(np.zeros_like(trial.q))
            # RTX double-buffers deforming mesh vertices. Alternate between
            # two sub-micron displacements so both GPU vertex buffers carry
            # the current intervention even when the synthetic bag is static.
            trial.packets[0].asset.update_visual(centers+[0.,0.,1.e-6*(frame%2)],rotations)
            trial.world.render()
            trial.tick+=1
            if frame==8:
                previous=trial.read_cameras(settle_render=True)["chest_rgb"]
                stamp=trial.tick/hz
        view=trial.read_cameras(settle_render=True)
        view.update(previous_chest_rgb=previous, previous_time_s=stamp)
        _,cloud=temporal.predict(view,pouch_cloud=True)
        oracle=command(truth)
        fixed_error=pose_error(nominal,oracle)
        row=dict(case=idx,yaw_deg=yaw,tilt_deg=roll,height_mm=height_mm,
                 fixed_mm=fixed_error[0]*1000,fixed_deg=fixed_error[1],usable=False)
        try:
            pose,evidence=observer.measure(view,expected,cloud)
            response=command(pose)
            error,angle=pose_error(response,oracle)
            dp,da=pose_error(pose,truth)
            row.update(**evidence,usable=True,visual_mm=error*1000,visual_deg=angle,
                       center_error_mm=dp*1000,attitude_error_deg=da,
                       commanded_center_m=response.center.tolist(),commanded_rotation=response.rotation.tolist())
        except UnseenPouch as exc:
            row["reason"]=str(exc)
        measurements.append(row)
    (directory/"visual-pose-bench.json").write_text(json.dumps(
        dict(setup="Rendered paired interventions at constant encoder pose; seating commands compared with independent simulator labels.",
             fixed_q=q.tolist(),cases=measurements),indent=2,allow_nan=False)+"\n")
