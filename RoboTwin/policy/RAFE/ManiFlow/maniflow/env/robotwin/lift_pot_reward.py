"""Bounded, state-based progress for RoboTwin 2's two-arm lift_pot task."""

import numpy as np


def _finite_vector(value, size, name):
    vector = np.asarray(value, dtype=float)
    if vector.shape != (size,) or not np.isfinite(vector).all():
        raise ValueError(f"Invalid lift_pot {name}: {vector}")
    return vector


def _world_axis(quaternion, axis, name):
    quaternion = _finite_vector(quaternion, 4, name)
    norm = np.linalg.norm(quaternion)
    if norm < 1.0e-6:
        raise ValueError(f"Invalid lift_pot zero quaternion: {name}")
    w, *xyz = quaternion / norm  # SAPIEN uses wxyz.
    cross = np.cross(xyz, axis)
    return axis + 2.0 * (w * cross + np.cross(xyz, cross))


_ARMS = ("left", "right")
_Y = np.array([0.0, 1.0, 0.0])
_Z = np.array([0.0, 0.0, 1.0])


class LiftPotReward:
    def __init__(
        self, reach_scale=0.10, grasp_distance=0.03, grasp_scale=0.02,
        target_height=0.83, min_lift_height=0.02,
        alignment_angle_deg=45.0, max_relative_motion=0.025,
        pregrasp_opening=0.45, closed_opening=0.25,
        ready_steps=2, close_sync_steps=3, contact_steps=2, contact_radius=0.045,
    ):
        for name, value in (
            ("reach_scale", reach_scale), ("grasp_distance", grasp_distance),
            ("grasp_scale", grasp_scale), ("target_height", target_height),
            ("min_lift_height", min_lift_height),
            ("max_relative_motion", max_relative_motion), ("contact_radius", contact_radius),
        ):
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"task_reward.{name} must be finite and positive")
            setattr(self, name, float(value))
        if not 0.0 < alignment_angle_deg < 90.0:
            raise ValueError("task_reward.alignment_angle_deg must be between 0 and 90")
        self.min_alignment = float(np.cos(np.deg2rad(alignment_angle_deg)))
        if not 0.0 <= closed_opening < pregrasp_opening <= 1.0:
            raise ValueError("Expected 0 <= closed_opening < pregrasp_opening <= 1")
        self.pregrasp_opening = float(pregrasp_opening)
        self.closed_opening = float(closed_opening)
        for name, value, minimum in (
            ("ready_steps", ready_steps, 1), ("contact_steps", contact_steps, 1),
            ("close_sync_steps", close_sync_steps, 0),
        ):
            if type(value) is not int or value < minimum:
                raise ValueError(f"task_reward.{name} must be an integer >= {minimum}")
            setattr(self, name, value)
        self.initial_height = None

    def reset(self, task):
        self.initial_height = float(_finite_vector(task.pot.get_pose().p, 3, "pot position")[2])
        self._last_step = None
        self._last_result = None
        self._previous_offset = None
        self._ready_count = np.zeros(2, dtype=int)
        self._contact_count = np.zeros(2, dtype=int)
        self._can_close = False
        self._closing_step = [None, None]
        # The two UR5 articulations reuse link names. Match contacts by entity ID.
        self._pot_links = {link.entity.per_scene_id for link in task.pot.link_dict.values()}
        self._finger_arm = {}
        for index, arm in enumerate(_ARMS):
            robot = task.robot
            entity = getattr(robot, f"{arm}_entity")
            finger_names = getattr(robot, f"{arm}_fix_gripper_name")
            for name in finger_names:
                link = entity.find_link_by_name(name)
                self._finger_arm[link.entity.per_scene_id] = index

    def _handle_contacts(self, task, handles, candidates):
        touching = np.zeros(2, dtype=bool)
        if not candidates.any():
            return touching
        for contact in task.scene.get_contacts():
            first, second = (body.entity.per_scene_id for body in contact.bodies)
            if second in self._pot_links:
                first, second = second, first
            arm = self._finger_arm.get(second)
            if first not in self._pot_links or arm is None or not candidates[arm] or touching[arm]:
                continue
            touching[arm] = any(
                np.linalg.norm(point.position - handles[arm]) <= self.contact_radius
                and np.dot(point.impulse, point.impulse) > 0.0
                for point in contact.points
            )
        return touching

    def evaluate(self, task):
        if self.initial_height is None:
            raise RuntimeError("LiftPotReward.reset must run before evaluate")
        step = int(task.take_action_cnt)
        if step == self._last_step:
            return dict(self._last_result)
        pose = task.pot.get_pose()
        position = _finite_vector(pose.p, 3, "pot position")
        upright = float(np.clip(_world_axis(pose.q, _Z, "pot quaternion")[2], -1.0, 1.0))
        level = max(upright, 0.0)

        handles, offsets, alignments, openings = [], [], [], []
        for index, arm in enumerate(_ARMS):
            handle = task.pot.get_contact_point(index, "pose")
            handle_position = _finite_vector(handle.p, 3, f"{arm} handle")
            tcp = _finite_vector(getattr(task.robot, f"get_{arm}_tcp_pose")(), 7, f"{arm} TCP")
            # get_grasp_pose maps TCP Y to -handle Z. Either direction of the
            # closing axis is valid for the symmetric two-finger gripper.
            tcp_axis = _world_axis(tcp[3:], _Y, f"{arm} TCP quaternion")
            handle_axis = _world_axis(handle.q, _Z, f"{arm} handle quaternion")
            handles.append(handle_position)
            offsets.append(tcp[:3] - handle_position)
            alignments.append(abs(float(tcp_axis @ handle_axis)))
            openings.append(getattr(task.robot, f"get_{arm}_gripper_val")())

        offsets = np.asarray(offsets)
        distances = np.linalg.norm(offsets, axis=1)
        openings = _finite_vector(openings, 2, "gripper opening")
        alignment = np.clip(alignments, 0.0, 1.0)
        reaches = 1.0 - np.tanh(distances / self.reach_scale)
        proximity = 1.0 - np.tanh(np.maximum(distances - self.grasp_distance, 0.0) / self.grasp_scale)
        at_pose = (distances <= self.grasp_distance) & (alignment >= self.min_alignment)
        slow = np.zeros(2, dtype=bool)
        consecutive = self._last_step is not None and step == self._last_step + 1
        if consecutive:
            slow = np.linalg.norm(offsets - self._previous_offset, axis=1) <= self.max_relative_motion
        self._ready_count = np.where(at_pose & slow, self._ready_count + 1, 0)
        self._previous_offset = offsets

        closing = openings < self.pregrasp_opening
        if not consecutive or not at_pose.all():
            self._can_close = False
            self._closing_step = [None, None]
        if (self._ready_count >= self.ready_steps).all() and not closing.any():
            self._can_close = True
        for arm in range(2):
            if not closing[arm]:
                self._closing_step[arm] = None
            elif self._can_close and self._closing_step[arm] is None:
                self._closing_step[arm] = step
        close_seen = [start is not None for start in self._closing_step]
        synchronized = all(close_seen) and abs(self._closing_step[0] - self._closing_step[1]) <= self.close_sync_steps
        closure = np.clip(
            (self.pregrasp_opening - openings) / (self.pregrasp_opening - self.closed_opening), 0.0, 1.0,
        )
        contacts = self._handle_contacts(task, handles, at_pose & (openings <= self.closed_opening))
        self._contact_count = np.where(contacts & slow, self._contact_count + 1, 0)
        holding = self._contact_count >= self.contact_steps
        dual_hold = bool(holding.all())

        reach = float(np.mean(reaches))
        alignment_progress = float(np.mean(proximity * alignment))
        grasps = 0.5 * (closure * close_seen + holding)
        grasp = float(np.mean(grasps))
        height_gain = float(position[2] - self.initial_height)
        height_progress = float(np.clip(
            height_gain / max(self.target_height - self.initial_height, self.min_lift_height), 0.0, 1.0,
        ))
        stability = dual_hold * level
        lift = height_progress * stability
        progress = (
            0.30 * reach + 0.10 * alignment_progress + 0.10 * self._can_close
            + 0.10 * synchronized + 0.15 * grasp + 0.35 * lift
        )
        if bool(getattr(task, "eval_success", False)):
            progress = 1.0
        self._last_step = step
        self._last_result = {
            "progress": float(progress), "reach": reach, "grasp": grasp,
            "lift": lift, "stability": stability, "upright": upright,
            "height": float(position[2]), "height_gain": height_gain,
            "height_progress": height_progress,
            "alignment": alignment_progress, "both_ready": float(self._can_close),
            "synchronized_close": float(synchronized), "dual_hold": float(dual_hold),
            "unilateral_lift": float(height_gain >= 0.5 * self.min_lift_height and holding.sum() == 1),
        }
        for index, arm in enumerate(_ARMS):
            self._last_result.update({
                f"{arm}_reach": float(reaches[index]), f"{arm}_grasp": float(grasps[index]),
                f"{arm}_distance": float(distances[index]), f"{arm}_alignment": float(alignment[index]),
                f"{arm}_ready": float(self._ready_count[index] >= self.ready_steps),
                f"{arm}_contact": float(contacts[index]),
                f"{arm}_hold": float(holding[index]),
            })
        return dict(self._last_result)
