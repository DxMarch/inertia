"""Privileged map expert for DAgger: pure pursuit on the centreline plus a curvature speed profile.

Adapted from the template's `_fast_map_teacher_action` (participants/driving_dataset.py), which is not
importable with the public simulator. The template's defaults (max 5.4 m/s, 4.2 m/s^2 lateral) are
far below what the car can do (mu = 1.05 => ~10 m/s^2); the limits are parameters here.
"""
import math

import numpy as np


def expert_action(geometry, x, y, yaw, speed, *, max_speed=8.0, lateral_accel=4.2, braking=5.6,
                  lateral_offset=0.0, lookahead_gain=0.16):
    progress = geometry.project(x, y).s_m
    lookahead = float(np.clip(0.85 + lookahead_gain * speed, 0.95, 1.75))
    goal_x, goal_y, _ = geometry.point_at(progress + lookahead, lateral_offset)
    dx, dy = goal_x - x, goal_y - y
    lateral = -math.sin(yaw) * dx + math.cos(yaw) * dy
    pursuit = 2.0 * lateral / max(dx * dx + dy * dy, 0.05)
    steering = float(np.clip(math.atan(0.33 * pursuit), -0.4, 0.4))

    distances = np.arange(0.0, 9.0, 1.0)
    points = np.array([geometry.point_at(progress + d, lateral_offset)[:2] for d in distances])
    headings = np.arctan2(*np.diff(points, axis=0).T[::-1])
    bend = np.abs(np.diff(np.unwrap(headings)))
    corner_speed = np.sqrt(lateral_accel / np.maximum(bend, 1e-4))
    approach_speed = np.sqrt(corner_speed ** 2 + braking * np.maximum(0.0, distances[1:-1] - 0.7))
    speed_limit = math.sqrt((lateral_accel + 0.2) / max(abs(pursuit), 1e-4))
    target = float(np.clip(min(max_speed, float(approach_speed.min()), speed_limit), 1.0, max_speed))
    return steering, target
