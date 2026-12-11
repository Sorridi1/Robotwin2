"""State-based shaping for RoboTwin 2's beat_block_hammer task.

This module reads poses and contacts only; it never calls a planner or an expert.
The wrapper differences the bounded potential after each executed action.
"""

import numpy as np


def _position(value):
    result = np.asarray(value, dtype=float)
    if result.shape != (3,) or not np.isfinite(result).all():
        raise ValueError(f"Invalid beat_block_hammer reward position: {result}")
    return result


class BeatBlockHammerReward:
    def __init__(
        self, reach_scale=0.10, grasp_scale=0.04, lift_height=0.07,
        alignment_scale=0.10, strike_scale=0.04, min_grasp_contacts=2,
    ):
        for name, value in (
            ("reach_scale", reach_scale), ("grasp_scale", grasp_scale),
            ("lift_height", lift_height), ("alignment_scale", alignment_scale),
            ("strike_scale", strike_scale),
        ):
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"task_reward.{name} must be finite and positive")
            setattr(self, name, float(value))
        if int(min_grasp_contacts) != min_grasp_contacts or min_grasp_contacts < 1:
            raise ValueError("task_reward.min_grasp_contacts must be a positive integer")
        self.min_grasp_contacts = int(min_grasp_contacts)
        self.arm = None

    def reset(self, task):
        target = _position(task.block.get_functional_point(1, "pose").p)
        self.arm = "left" if target[0] < 0 else "right"
        self.initial_handle_z = float(_position(task.hammer.get_contact_point(0, "pose").p)[2])
        # Both UR5 articulations use the same link names. Compare actual entities,
        # so contacts on the other arm cannot be mistaken for this arm's grasp.
        robot = task.robot
        links = getattr(robot, f"{self.arm}_entity").get_links()
        fixed_names = set(getattr(robot, f"{self.arm}_fix_gripper_name", []))
        fixed = [link.entity for link in links if link.get_name() in fixed_names]
        moving = [joint.child_link.entity for joint, _, _ in getattr(robot, f"{self.arm}_gripper")]
        # WSG has separate fixed finger pads; count those instead of also counting
        # their parent links as additional fingers.
        self.fingers = fixed if len(fixed) >= self.min_grasp_contacts else moving
        if len({id(entity) for entity in self.fingers}) < self.min_grasp_contacts:
            raise ValueError("Not enough gripper links for task_reward.min_grasp_contacts")

    def evaluate(self, task):
        if self.arm is None:
            raise RuntimeError("BeatBlockHammerReward.reset must run before evaluate")
        handle = _position(task.hammer.get_contact_point(0, "pose").p)
        head = _position(task.hammer.get_functional_point(0, "pose").p)
        target = _position(task.block.get_functional_point(1, "pose").p)
        tcp = _position(getattr(task.robot, f"get_{self.arm}_tcp_pose")()[:3])
        opening = float(getattr(task.robot, f"get_{self.arm}_gripper_val")())
        if not np.isfinite(opening):
            raise ValueError("Nonfinite beat_block_hammer gripper value")

        touched = set()
        for contact in task.scene.get_contacts():
            if not contact.points:
                continue
            first, second = (body.entity for body in contact.bodies)
            if first is task.hammer.actor:
                other = second
            elif second is task.hammer.actor:
                other = first
            else:
                continue
            if any(other is finger for finger in self.fingers):
                touched.add(id(other))

        reach_distance = float(np.linalg.norm(tcp - handle))
        xy_distance = float(np.linalg.norm(head[:2] - target[:2]))
        z_distance = float(abs(head[2] - target[2]))
        reach = float(1.0 - np.tanh(reach_distance / self.reach_scale))
        proximity = float(1.0 - np.tanh(reach_distance / self.grasp_scale))
        closure = float(np.clip((0.8 - opening) / 0.6, 0.0, 1.0))
        held = float(len(touched) >= self.min_grasp_contacts and opening < 0.8)
        # Closing near the handle supplies a small signal before bilateral contact.
        # Transport rewards require current physical contact and disappear on drop.
        grasp = closure * (0.25 * proximity + 0.75 * held)
        lift = held * float(np.clip((handle[2] - self.initial_handle_z) / self.lift_height, 0.0, 1.0))
        alignment = held * float(1.0 - np.tanh(xy_distance / self.alignment_scale))
        strike = alignment * float(1.0 - np.tanh(z_distance / self.strike_scale))
        progress = 0.10 * reach + 0.15 * grasp + 0.15 * lift + 0.25 * alignment + 0.35 * strike
        # The benchmark success flag is authoritative, even if the final contact
        # differs from the shaping heuristic (e.g. only one finger still touches).
        if bool(getattr(task, "eval_success", False)):
            progress = 1.0
        return {
            "arm": self.arm, "progress": float(progress), "reach": reach,
            "grasp": float(grasp), "held": held, "lift": lift,
            "alignment": alignment, "strike": strike,
            "gripper_contacts": len(touched), "reach_distance": reach_distance,
            "xy_distance": xy_distance, "z_distance": z_distance,
        }
