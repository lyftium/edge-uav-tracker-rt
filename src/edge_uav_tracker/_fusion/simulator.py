"""Deterministic synthetic aerial trajectory + multi-rate IMU/baro/optical-flow/GNSS simulator."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class FlightStep:
    step_idx: int
    t_s: float
    dt: float
    true_state: tuple[float, float, float, float, float, float]
    imu_accel: tuple[float, float, float]
    baro_z: float | None
    optflow_vxy: tuple[float, float] | None
    gnss_xyz: tuple[float, float, float] | None
    gnss_is_spoofed: bool


@dataclass(frozen=True)
class ScenarioConfig:
    name: str
    seed: int
    duration_s: float = 40.0
    dt: float = 0.05  # 20 Hz base rate
    imu_noise_std: float = 0.20
    imu_bias: tuple[float, float, float] = (0.04, -0.03, 0.02)
    baro_noise_std: float = 0.60
    optflow_noise_std: float = 0.25
    gnss_noise_xy: float = 1.20
    gnss_noise_z: float = 1.80
    gnss_period_steps: int = 4  # 5 Hz GNSS
    gnss_spoof_prob: float = 0.0
    gnss_spoof_jump_m: float = 35.0
    gnss_blackout_window: tuple[float, float] | None = None
    aggressive_maneuver: bool = False


def generate_flight(cfg: ScenarioConfig) -> list[FlightStep]:
    """Generate a reproducible synthetic aerial flight with degraded GNSS."""
    rng = random.Random(cfg.seed)
    n_steps = int(round(cfg.duration_s / cfg.dt))
    px, py, pz = 0.0, 0.0, 120.0
    vx, vy, vz = 12.0, 0.0, 0.0

    steps: list[FlightStep] = []
    for k in range(n_steps):
        t = k * cfg.dt
        if cfg.aggressive_maneuver:
            ax = 2.4 * math.sin(0.45 * t)
            ay = 2.8 * math.cos(0.35 * t)
            az = 0.6 * math.sin(0.30 * t)
        else:
            ax = 0.8 * math.sin(0.20 * t)
            ay = 1.1 * math.cos(0.18 * t)
            az = 0.25 * math.sin(0.15 * t)

        half_dt2 = 0.5 * cfg.dt * cfg.dt
        px += vx * cfg.dt + ax * half_dt2
        py += vy * cfg.dt + ay * half_dt2
        pz += vz * cfg.dt + az * half_dt2
        vx += ax * cfg.dt
        vy += ay * cfg.dt
        vz += az * cfg.dt

        imu = (
            ax + cfg.imu_bias[0] + rng.gauss(0.0, cfg.imu_noise_std),
            ay + cfg.imu_bias[1] + rng.gauss(0.0, cfg.imu_noise_std),
            az + cfg.imu_bias[2] + rng.gauss(0.0, cfg.imu_noise_std),
        )
        baro = pz + rng.gauss(0.0, cfg.baro_noise_std)
        optflow = (
            vx + rng.gauss(0.0, cfg.optflow_noise_std),
            vy + rng.gauss(0.0, cfg.optflow_noise_std),
        )

        in_blackout = False
        if cfg.gnss_blackout_window is not None:
            t0, t1 = cfg.gnss_blackout_window
            in_blackout = t0 <= t <= t1

        gnss = None
        spoofed = False
        if not in_blackout and (k % cfg.gnss_period_steps == 0):
            gx = px + rng.gauss(0.0, cfg.gnss_noise_xy)
            gy = py + rng.gauss(0.0, cfg.gnss_noise_xy)
            gz = pz + rng.gauss(0.0, cfg.gnss_noise_z)
            if cfg.gnss_spoof_prob > 0.0 and k > 10 and rng.random() < cfg.gnss_spoof_prob:
                spoofed = True
                angle = rng.uniform(0.0, 2.0 * math.pi)
                gx += cfg.gnss_spoof_jump_m * math.cos(angle)
                gy += cfg.gnss_spoof_jump_m * math.sin(angle)
                gz += rng.choice([-1.0, 1.0]) * (0.4 * cfg.gnss_spoof_jump_m)
            gnss = (gx, gy, gz)

        steps.append(
            FlightStep(
                step_idx=k,
                t_s=round(t, 4),
                dt=cfg.dt,
                true_state=(px, py, pz, vx, vy, vz),
                imu_accel=imu,
                baro_z=baro,
                optflow_vxy=optflow,
                gnss_xyz=gnss,
                gnss_is_spoofed=spoofed,
            )
        )
    return steps
