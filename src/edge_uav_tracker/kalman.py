"""Constant-velocity 2D bounding-box Kalman filter (pure Python stdlib, zero allocations)."""

from __future__ import annotations

from dataclasses import dataclass
import math

BBox = tuple[float, float, float, float]  # (x1, y1, x2, y2)


def bbox_iou(a: BBox, b: BBox) -> float:
    """Compute Intersection-over-Union between two (x1, y1, x2, y2) boxes."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def bbox_to_cxcywh(b: BBox) -> tuple[float, float, float, float]:
    w = max(1.0, b[2] - b[0])
    h = max(1.0, b[3] - b[1])
    return (b[0] + 0.5 * w, b[1] + 0.5 * h, w, h)


def cxcywh_to_bbox(cx: float, cy: float, w: float, h: float) -> BBox:
    hw = 0.5 * max(1.0, w)
    hh = 0.5 * max(1.0, h)
    return (cx - hw, cy - hh, cx + hw, cy + hh)


@dataclass
class _AxisFilter:
    """1D constant-velocity Kalman filter [pos, vel] with closed-form 2x2 covariance."""

    pos: float
    vel: float = 0.0
    p00: float = 25.0
    p01: float = 0.0
    p11: float = 100.0

    def predict(self, dt: float, q_pos: float, q_vel: float) -> float:
        self.pos += self.vel * dt
        p00 = self.p00 + 2.0 * dt * self.p01 + dt * dt * self.p11 + q_pos
        p01 = self.p01 + dt * self.p11
        p11 = self.p11 + q_vel
        self.p00, self.p01, self.p11 = p00, p01, p11
        return self.pos

    def update(self, z: float, r_meas: float) -> float:
        y = z - self.pos
        s = self.p00 + r_meas
        k0 = self.p00 / s
        k1 = self.p01 / s
        self.pos += k0 * y
        self.vel += k1 * y
        p00 = (1.0 - k0) * self.p00
        p01 = (1.0 - k0) * self.p01
        p11 = self.p11 - k1 * self.p01
        self.p00 = max(1e-6, p00)
        self.p01 = p01
        self.p11 = max(1e-6, p11)
        return self.pos

    def innovation_sq_norm(self, z: float, r_meas: float) -> float:
        y = z - self.pos
        s = self.p00 + r_meas
        return (y * y) / s


class ConstantVelocityBoxKalman:
    """Decoupled 2D constant-velocity filter on (cx, cy) + EMA on (w, h)."""

    def __init__(
        self,
        bbox: BBox,
        *,
        q_pos: float = 1.5,
        q_vel: float = 4.0,
        r_meas: float = 9.0,
        size_alpha: float = 0.35,
    ) -> None:
        cx, cy, w, h = bbox_to_cxcywh(bbox)
        self.fx = _AxisFilter(pos=cx)
        self.fy = _AxisFilter(pos=cy)
        self.w = w
        self.h = h
        self.q_pos = q_pos
        self.q_vel = q_vel
        self.r_meas = r_meas
        self.size_alpha = size_alpha

    def predict(self, dt: float = 1.0) -> BBox:
        cx = self.fx.predict(dt, self.q_pos, self.q_vel)
        cy = self.fy.predict(dt, self.q_pos, self.q_vel)
        return cxcywh_to_bbox(cx, cy, self.w, self.h)

    def apply_cmc(
        self,
        dx: float,
        dy: float,
        dtheta: float = 0.0,
        img_cx: float = 640.0,
        img_cy: float = 360.0,
    ) -> None:
        """Apply camera motion compensation (rigid roll + pan/tilt shift) to predicted state."""
        if dx == 0.0 and dy == 0.0 and dtheta == 0.0:
            return
        if dtheta != 0.0:
            cos_t = math.cos(dtheta)
            sin_t = math.sin(dtheta)
            rx = self.fx.pos - img_cx
            ry = self.fy.pos - img_cy
            self.fx.pos = img_cx + cos_t * rx - sin_t * ry + dx
            self.fy.pos = img_cy + sin_t * rx + cos_t * ry + dy
            vx = self.fx.vel
            vy = self.fy.vel
            self.fx.vel = cos_t * vx - sin_t * vy
            self.fy.vel = sin_t * vx + cos_t * vy
        else:
            self.fx.pos += dx
            self.fy.pos += dy

    def update(self, bbox: BBox) -> BBox:
        cx, cy, w, h = bbox_to_cxcywh(bbox)
        ncx = self.fx.update(cx, self.r_meas)
        ncy = self.fy.update(cy, self.r_meas)
        a = self.size_alpha
        self.w = (1.0 - a) * self.w + a * w
        self.h = (1.0 - a) * self.h + a * h
        return cxcywh_to_bbox(ncx, ncy, self.w, self.h)

    def bbox(self) -> BBox:
        return cxcywh_to_bbox(self.fx.pos, self.fy.pos, self.w, self.h)

    def mahalanobis_sq(self, bbox: BBox) -> float:
        cx, cy, _, _ = bbox_to_cxcywh(bbox)
        return self.fx.innovation_sq_norm(cx, self.r_meas) + self.fy.innovation_sq_norm(cy, self.r_meas)
