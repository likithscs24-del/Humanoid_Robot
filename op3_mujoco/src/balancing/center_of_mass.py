"""Centre of mass and support polygon.

Total mass is 3.147 kg; about 43 % of it is the torso (body_link, 1.349 kg), and each leg
is about 0.59 kg, so leg swing moves the CoM noticeably and has to be compensated.
"""
from __future__ import annotations

import mujoco
import numpy as np


def _convex_hull(pts):
    pts = sorted(set(map(tuple, np.round(pts, 6))))
    if len(pts) <= 2:
        return np.array(pts)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def signed_distance_to_polygon(p, hull):
    """Positive inside, negative outside (2D)."""
    if len(hull) < 3:
        return -np.inf if len(hull) == 0 else -float(np.min(np.linalg.norm(hull - p, axis=1)))
    d_min, inside = np.inf, True
    n = len(hull)
    for i in range(n):
        a, b = hull[i], hull[(i + 1) % n]
        e = b - a
        t = np.clip(np.dot(p - a, e) / np.dot(e, e), 0, 1)
        d_min = min(d_min, np.linalg.norm(p - (a + t * e)))
        if e[0] * (p[1] - a[1]) - e[1] * (p[0] - a[0]) < 0:
            inside = False
    return d_min if inside else -d_min


class CenterOfMass:
    def __init__(self, model):
        self.model = model
        self.root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "body_link")
        self.mass = float(model.body_subtreemass[self.root])
        self.floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.foot_bodies = {
            "left": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "l_ank_roll_link"),
            "right": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "r_ank_roll_link"),
        }

    def position(self, data):
        return data.subtree_com[self.root].copy()

    def velocity(self, data):
        mujoco.mj_subtreeVel(self.model, data)
        return data.subtree_linvel[self.root].copy()

    def foot_contacts(self, data):
        """Return {'left': [(point, normal_force)], 'right': [...]} for floor contacts."""
        out = {"left": [], "right": []}
        f6 = np.zeros(6)
        for i in range(data.ncon):
            c = data.contact[i]
            if self.floor not in (c.geom1, c.geom2):
                continue
            other = c.geom2 if c.geom1 == self.floor else c.geom1
            body = self.model.geom_bodyid[other]
            for side, bid in self.foot_bodies.items():
                if body == bid:
                    mujoco.mj_contactForce(self.model, data, i, f6)
                    out[side].append((c.pos.copy(), abs(f6[0])))
        return out

    def support_polygon(self, data):
        cts = self.foot_contacts(data)
        pts = [p[:2] for side in cts.values() for p, f in side if f > 1e-3]
        return _convex_hull(np.array(pts)) if pts else np.zeros((0, 2))

    def stability_margin(self, data):
        hull = self.support_polygon(data)
        return signed_distance_to_polygon(self.position(data)[:2], hull)
