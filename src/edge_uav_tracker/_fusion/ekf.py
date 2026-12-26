"""6-state [px, py, pz, vx, vy, vz] Joseph-form EKF with chi-squared Mahalanobis outlier gating."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .linalg import Matrix, eye, invert_spd, matadd, matmul, matsub, quad_form, symmetrize, transpose, zeros

# 99% chi-squared thresholds for 1, 2, and 3 degrees of freedom
CHI2_99 = {1: 6.635, 2: 9.210, 3: 11.345}


@dataclass(frozen=True)
class EkfConfig:
    q_accel: float = 0.35
    r_gnss_xy: float = 2.25
    r_gnss_z: float = 4.00
    r_baro_z: float = 0.64
    r_optflow_v: float = 0.16
    use_chi2_gating: bool = True
    gnss_chi2_gate: float = CHI2_99[3]
    baro_chi2_gate: float = CHI2_99[1]
    optflow_chi2_gate: float = CHI2_99[2]


@dataclass(frozen=True)
class UpdateReceipt:
    sensor: str
    accepted: bool
    nis: float
    gate: float


class JosephEkf6D:
    """Numerically stable Joseph-form EKF for 3D position + velocity estimation."""

    def __init__(self, initial_state: list[float] | None = None, config: EkfConfig | None = None) -> None:
        self.cfg = config or EkfConfig()
        self.x: list[float] = list(initial_state) if initial_state is not None else [0.0] * 6
        if len(self.x) != 6 or any(not math.isfinite(v) for v in self.x):
            raise ValueError("State vector must contain 6 finite values")
        self.P: Matrix = eye(6)
        for i in range(3):
            self.P[i][i] = 4.0
            self.P[i + 3][i + 3] = 1.0

    def predict(self, accel_xyz: tuple[float, float, float], dt: float) -> list[float]:
        """Constant-acceleration kinematic prediction with discrete white-noise process covariance."""
        if len(accel_xyz) != 3 or any(not math.isfinite(v) for v in accel_xyz):
            raise ValueError("IMU acceleration must contain 3 finite values")
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("Prediction timestep must be finite and positive")
        ax, ay, az = accel_xyz
        half_dt2 = 0.5 * dt * dt
        self.x[0] += self.x[3] * dt + ax * half_dt2
        self.x[1] += self.x[4] * dt + ay * half_dt2
        self.x[2] += self.x[5] * dt + az * half_dt2
        self.x[3] += ax * dt
        self.x[4] += ay * dt
        self.x[5] += az * dt

        F = eye(6)
        F[0][3] = dt
        F[1][4] = dt
        F[2][5] = dt

        q = self.cfg.q_accel
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt2 * dt2
        Q = zeros(6, 6)
        for i in range(3):
            Q[i][i] = 0.25 * dt4 * q
            Q[i][i + 3] = 0.5 * dt3 * q
            Q[i + 3][i] = 0.5 * dt3 * q
            Q[i + 3][i + 3] = dt2 * q

        FP = matmul(F, self.P)
        self.P = symmetrize(matadd(matmul(FP, transpose(F)), Q))
        return list(self.x)

    def _linear_update(
        self,
        sensor: str,
        z: list[float],
        H: Matrix,
        R: Matrix,
        gate: float,
        predicted: list[float] | None = None,
    ) -> UpdateReceipt:
        if any(not math.isfinite(v) for v in z):
            return UpdateReceipt(sensor=sensor, accepted=False, nis=math.inf, gate=gate)

        m = len(z)
        hx = predicted if predicted is not None else [
            sum(H[r][c] * self.x[c] for c in range(6)) for r in range(m)
        ]
        y = [z[r] - hx[r] for r in range(m)]

        HP = matmul(H, self.P)
        Ht = transpose(H)
        S = symmetrize(matadd(matmul(HP, Ht), R))
        S_inv = invert_spd(S)
        nis = quad_form(y, S_inv)

        if self.cfg.use_chi2_gating and nis > gate:
            return UpdateReceipt(sensor=sensor, accepted=False, nis=nis, gate=gate)

        K = matmul(matmul(self.P, Ht), S_inv)
        for i in range(6):
            self.x[i] += sum(K[i][j] * y[j] for j in range(m))

        # Joseph stabilized covariance update: P = (I - KH) P (I - KH)^T + K R K^T
        I_KH = matsub(eye(6), matmul(K, H))
        term1 = matmul(matmul(I_KH, self.P), transpose(I_KH))
        term2 = matmul(matmul(K, R), transpose(K))
        self.P = symmetrize(matadd(term1, term2))
        return UpdateReceipt(sensor=sensor, accepted=True, nis=nis, gate=gate)

    def update_gnss(self, pos_xyz: tuple[float, float, float]) -> UpdateReceipt:
        H = zeros(3, 6)
        H[0][0] = 1.0
        H[1][1] = 1.0
        H[2][2] = 1.0
        R = zeros(3, 3)
        R[0][0] = self.cfg.r_gnss_xy
        R[1][1] = self.cfg.r_gnss_xy
        R[2][2] = self.cfg.r_gnss_z
        return self._linear_update("gnss", list(pos_xyz), H, R, self.cfg.gnss_chi2_gate)

    def update_baro(self, alt_z: float) -> UpdateReceipt:
        H = [[0.0, 0.0, 1.0, 0.0, 0.0, 0.0]]
        R = [[self.cfg.r_baro_z]]
        return self._linear_update("baro", [alt_z], H, R, self.cfg.baro_chi2_gate)

    def update_optflow(self, vel_xy: tuple[float, float]) -> UpdateReceipt:
        H = zeros(2, 6)
        H[0][3] = 1.0
        H[1][4] = 1.0
        R = zeros(2, 2)
        R[0][0] = self.cfg.r_optflow_v
        R[1][1] = self.cfg.r_optflow_v
        return self._linear_update("optflow", list(vel_xy), H, R, self.cfg.optflow_chi2_gate)

    def range_prediction(
        self, beacon_xyz: tuple[float, float, float]
    ) -> tuple[float, list[list[float]]]:
        """Nonlinear Euclidean range to a fixed beacon and its Jacobian."""
        delta = [self.x[i] - beacon_xyz[i] for i in range(3)]
        distance = math.sqrt(sum(d * d for d in delta))
        H = zeros(1, 6)
        if distance > 1e-9:
            for i in range(3):
                H[0][i] = delta[i] / distance
        return distance, H

    def update_range(
        self,
        measured_range: float,
        beacon_xyz: tuple[float, float, float],
        variance: float = 1.0,
    ) -> UpdateReceipt:
        """Fuse a nonlinear range measurement from a known ground beacon."""
        gate = CHI2_99[1]
        if (
            len(beacon_xyz) != 3
            or any(not math.isfinite(v) for v in beacon_xyz)
            or not math.isfinite(measured_range)
            or measured_range < 0.0
            or not math.isfinite(variance)
            or variance <= 0.0
        ):
            return UpdateReceipt(sensor="range", accepted=False, nis=math.inf, gate=gate)
        distance, H = self.range_prediction(beacon_xyz)
        if distance <= 1e-9:
            return UpdateReceipt(sensor="range", accepted=False, nis=math.inf, gate=gate)
        return self._linear_update(
            "range", [measured_range], H, [[variance]], gate, predicted=[distance]
        )

    def nees(self, true_state: list[float]) -> float:
        """Compute Normalized Estimation Error Squared (expected value ~ 6.0 for consistent 6D EKF)."""
        err = [self.x[i] - true_state[i] for i in range(6)]
        P_inv = invert_spd(self.P)
        return quad_form(err, P_inv)
