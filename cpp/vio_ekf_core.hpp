#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace edge_vio {

struct Vec2 {
  double x{0.0};
  double y{0.0};
};

struct Vec3 {
  double x{0.0};
  double y{0.0};
  double z{0.0};
};

struct CameraIntrinsics {
  double fx{721.5377};
  double fy{721.5377};
  double cx{609.5593};
  double cy{172.8540};
  double k1{-0.22};
  double k2{0.06};
  double p1{0.0012};
  double p2{-0.0008};
  double k3{-0.01};

  Vec2 distort_normalized(double xn, double yn) const noexcept {
    const double r2 = xn * xn + yn * yn;
    const double r4 = r2 * r2;
    const double r6 = r4 * r2;
    const double radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r6;
    const double xd = xn * radial + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn);
    const double yd = yn * radial + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn;
    return {xd, yd};
  }

  Vec2 project_distorted(double x, double y, double z) const noexcept {
    const double inv_z = 1.0 / z;
    const Vec2 d = distort_normalized(x * inv_z, y * inv_z);
    return {fx * d.x + cx, fy * d.y + cy};
  }

  // Newton-Raphson inverse of Brown-Conrady distortion with finite-difference Jacobian fallback.
  Vec2 undistort_pixel(double u, double v, int max_iter = 20) const noexcept {
    const double target_x = (u - cx) / fx;
    const double target_y = (v - cy) / fy;
    double x = target_x;
    double y = target_y;
    for (int iter = 0; iter < max_iter; ++iter) {
      const Vec2 f = distort_normalized(x, y);
      const double ex = f.x - target_x;
      const double ey = f.y - target_y;
      if (ex * ex + ey * ey < 1e-22) {
        break;
      }
      const double r2 = x * x + y * y;
      const double r4 = r2 * r2;
      const double r6 = r4 * r2;
      const double radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r6;
      const double dr_dr2 = k1 + 2.0 * k2 * r2 + 3.0 * k3 * r4;
      const double j00 = radial + 2.0 * x * x * dr_dr2 + 2.0 * p1 * y + 6.0 * p2 * x;
      const double j01 = 2.0 * x * y * dr_dr2 + 2.0 * p1 * x + 2.0 * p2 * y;
      const double j10 = j01;
      const double j11 = radial + 2.0 * y * y * dr_dr2 + 6.0 * p1 * y + 2.0 * p2 * x;
      const double det = j00 * j11 - j01 * j10;
      if (std::fabs(det) < 1e-12) {
        x -= ex;
        y -= ey;
      } else {
        const double dx = (j11 * ex - j01 * ey) / det;
        const double dy = (-j10 * ex + j00 * ey) / det;
        x -= dx;
        y -= dy;
      }
    }
    return {x, y};
  }
};

struct StereoTriangulationResult {
  bool valid{false};
  Vec3 point_cam{};
  double sigma_z_m{0.0};
};

inline StereoTriangulationResult triangulate_stereo(
    double u_left,
    double v_left,
    double u_right,
    double fx,
    double fy,
    double cx,
    double cy,
    double baseline_m,
    double sigma_disp_px) noexcept {
  const double disp = u_left - u_right;
  if (disp <= 1e-6 || fx <= 0.0 || fy <= 0.0 || baseline_m <= 0.0 || sigma_disp_px < 0.0) {
    return {};
  }
  const double fb = fx * baseline_m;
  const double z = fb / disp;
  const double x = (u_left - cx) * z / fx;
  const double y = (v_left - cy) * z / fy;
  const double sigma_z = (z * z / fb) * sigma_disp_px;
  return {true, {x, y, z}, sigma_z};
}

struct GnssUpdateResult {
  bool accepted{false};
  double mahalanobis_d2{0.0};
};

struct AdaptiveGateConfig {
  double base_sigma_a{0.35};
  double max_sigma_a{4.5};
  double maneuver_d2_low{6.25};
  double spoof_d2_high{36.0};
  double inflate_gain{0.45};
  double decay_beta{0.90};
  double chi2_gate{11.345};
};

struct AdaptiveGnssResult {
  bool accepted{false};
  double mahalanobis_d2{0.0};
  double effective_sigma_a{0.35};
  bool maneuver_inflated{false};
};

// Zero-allocation 6-state constant-velocity EKF: [px, py, pz, vx, vy, vz].
// Uses Joseph-form covariance updates and a 3-DOF chi-squared GNSS spoof gate.
class SpoofGatedEkf6 {
 public:
  using Mat6 = std::array<std::array<double, 6>, 6>;
  using Vec6 = std::array<double, 6>;

  SpoofGatedEkf6() noexcept { reset(); }

  void reset(double init_pos_var = 4.0, double init_vel_var = 1.0) noexcept {
    x_ = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    P_ = {};
    for (int i = 0; i < 3; ++i) {
      P_[i][i] = init_pos_var;
      P_[i + 3][i + 3] = init_vel_var;
    }
    gnss_accepted_ = 0;
    gnss_rejected_ = 0;
    adaptive_sigma_a_ = 0.35;
  }

  void set_state(const Vec6& x) noexcept { x_ = x; }

  const Vec6& state() const noexcept { return x_; }
  const Mat6& covariance() const noexcept { return P_; }
  std::uint64_t gnss_accepted() const noexcept { return gnss_accepted_; }
  std::uint64_t gnss_rejected() const noexcept { return gnss_rejected_; }
  double adaptive_sigma_a() const noexcept { return adaptive_sigma_a_; }

  void predict_adaptive(double ax, double ay, double az, double dt) noexcept {
    predict(ax, ay, az, dt, adaptive_sigma_a_);
  }

  void predict(double ax, double ay, double az, double dt, double sigma_a) noexcept {
    const double dt2 = dt * dt;
    const double half_dt2 = 0.5 * dt2;
    x_[0] += x_[3] * dt + half_dt2 * ax;
    x_[1] += x_[4] * dt + half_dt2 * ay;
    x_[2] += x_[5] * dt + half_dt2 * az;
    x_[3] += dt * ax;
    x_[4] += dt * ay;
    x_[5] += dt * az;

    // F * P * F^T where F = [[I, dt*I], [0, I]].
    Mat6 FP{};
    for (int i = 0; i < 6; ++i) {
      for (int j = 0; j < 6; ++j) {
        FP[i][j] = (i < 3) ? (P_[i][j] + dt * P_[i + 3][j]) : P_[i][j];
      }
    }
    Mat6 nextP{};
    for (int i = 0; i < 6; ++i) {
      for (int j = 0; j < 6; ++j) {
        nextP[i][j] = (j < 3) ? (FP[i][j] + dt * FP[i][j + 3]) : FP[i][j];
      }
    }

    const double q = sigma_a * sigma_a;
    const double q_pp = q * 0.25 * dt2 * dt2;
    const double q_pv = q * 0.5 * dt2 * dt;
    const double q_vv = q * dt2;
    for (int i = 0; i < 3; ++i) {
      nextP[i][i] += q_pp;
      nextP[i][i + 3] += q_pv;
      nextP[i + 3][i] += q_pv;
      nextP[i + 3][i + 3] += q_vv;
    }
    symmetrize(nextP);
    P_ = nextP;
  }

  void update_scalar(int state_index, double measurement, double sigma) noexcept {
    const double r = sigma * sigma;
    const double s = P_[state_index][state_index] + r;
    if (s <= 1e-18) {
      return;
    }
    const double innov = measurement - x_[state_index];
    Vec6 K{};
    for (int i = 0; i < 6; ++i) {
      K[i] = P_[i][state_index] / s;
      x_[i] += K[i] * innov;
    }
    // Joseph form: (I - K H) P (I - K H)^T + K R K^T
    Mat6 A{};
    for (int i = 0; i < 6; ++i) {
      for (int j = 0; j < 6; ++j) {
        A[i][j] = (i == j ? 1.0 : 0.0) - (j == state_index ? K[i] : 0.0);
      }
    }
    Mat6 AP{};
    for (int i = 0; i < 6; ++i) {
      for (int j = 0; j < 6; ++j) {
        double sum = 0.0;
        for (int k = 0; k < 6; ++k) {
          sum += A[i][k] * P_[k][j];
        }
        AP[i][j] = sum;
      }
    }
    Mat6 nextP{};
    for (int i = 0; i < 6; ++i) {
      for (int j = 0; j < 6; ++j) {
        double sum = 0.0;
        for (int k = 0; k < 6; ++k) {
          sum += AP[i][k] * A[j][k];
        }
        nextP[i][j] = sum + K[i] * r * K[j];
      }
    }
    symmetrize(nextP);
    P_ = nextP;
  }

  void update_baro(double z_baro, double sigma_z) noexcept {
    update_scalar(2, z_baro, sigma_z);
  }

  void update_optflow(double vx_meas, double vy_meas, double sigma_v) noexcept {
    update_scalar(3, vx_meas, sigma_v);
    update_scalar(4, vy_meas, sigma_v);
  }

  GnssUpdateResult update_gnss(
      double gx,
      double gy,
      double gz,
      double sigma_pos,
      double chi2_gate = 11.345) noexcept {
    const std::array<double, 3> innov = {gx - x_[0], gy - x_[1], gz - x_[2]};
    const double r_var = sigma_pos * sigma_pos;

    std::array<std::array<double, 3>, 3> S{};
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        S[i][j] = P_[i][j] + (i == j ? r_var : 0.0);
      }
    }

    std::array<std::array<double, 3>, 3> S_inv{};
    if (!invert_3x3(S, S_inv)) {
      ++gnss_rejected_;
      return {false, 0.0};
    }

    double d2 = 0.0;
    for (int i = 0; i < 3; ++i) {
      double s_row = 0.0;
      for (int j = 0; j < 3; ++j) {
        s_row += S_inv[i][j] * innov[j];
      }
      d2 += innov[i] * s_row;
    }

    if (!std::isfinite(d2) || d2 > chi2_gate) {
      ++gnss_rejected_;
      return {false, d2};
    }

    // K = P[:, 0:3] * S_inv (6x3)
    std::array<std::array<double, 3>, 6> K{};
    for (int i = 0; i < 6; ++i) {
      for (int j = 0; j < 3; ++j) {
        K[i][j] = P_[i][0] * S_inv[0][j] + P_[i][1] * S_inv[1][j] + P_[i][2] * S_inv[2][j];
      }
    }

    for (int i = 0; i < 6; ++i) {
      x_[i] += K[i][0] * innov[0] + K[i][1] * innov[1] + K[i][2] * innov[2];
    }

    // Joseph form covariance update
    Mat6 A{};
    for (int i = 0; i < 6; ++i) {
      for (int j = 0; j < 6; ++j) {
        A[i][j] = (i == j ? 1.0 : 0.0) - (j < 3 ? K[i][j] : 0.0);
      }
    }
    Mat6 AP{};
    for (int i = 0; i < 6; ++i) {
      for (int j = 0; j < 6; ++j) {
        double sum = 0.0;
        for (int k = 0; k < 6; ++k) {
          sum += A[i][k] * P_[k][j];
        }
        AP[i][j] = sum;
      }
    }
    Mat6 nextP{};
    for (int i = 0; i < 6; ++i) {
      for (int j = 0; j < 6; ++j) {
        double sum = 0.0;
        for (int k = 0; k < 6; ++k) {
          sum += AP[i][k] * A[j][k];
        }
        const double krk =
            r_var * (K[i][0] * K[j][0] + K[i][1] * K[j][1] + K[i][2] * K[j][2]);
        nextP[i][j] = sum + krk;
      }
    }
    symmetrize(nextP);
    P_ = nextP;
    ++gnss_accepted_;
    return {true, d2};
  }

  // Two-band innovation-adaptive process-noise (Q-scaled) Joseph-form GNSS gate.
  // Freezes covariance on hard spoofing (> spoof_d2_high) while adapting sigma_a
  // smoothly inside the moderate maneuver band (maneuver_d2_low < d2 <= spoof_d2_high).
  AdaptiveGnssResult update_gnss_adaptive(
      double gx,
      double gy,
      double gz,
      double sigma_pos,
      const AdaptiveGateConfig& cfg = {}) noexcept {
    const std::array<double, 3> innov = {gx - x_[0], gy - x_[1], gz - x_[2]};
    const double r_var = sigma_pos * sigma_pos;

    auto compute_d2 = [&](const Mat6& cov,
                          std::array<std::array<double, 3>, 3>& S_inv_out,
                          double& d2_out) noexcept -> bool {
      std::array<std::array<double, 3>, 3> S{};
      for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
          S[i][j] = cov[i][j] + (i == j ? r_var : 0.0);
        }
      }
      if (!invert_3x3(S, S_inv_out)) {
        return false;
      }
      double sum = 0.0;
      for (int i = 0; i < 3; ++i) {
        double s_row = 0.0;
        for (int j = 0; j < 3; ++j) {
          s_row += S_inv_out[i][j] * innov[j];
        }
        sum += innov[i] * s_row;
      }
      d2_out = sum;
      return std::isfinite(d2_out);
    };

    std::array<std::array<double, 3>, 3> S_inv{};
    double d2 = 0.0;
    if (!compute_d2(P_, S_inv, d2)) {
      ++gnss_rejected_;
      return {false, 0.0, adaptive_sigma_a_, false};
    }

    // Hard-spoof band: reject immediately without inflating Q (prevents spoof poisoning).
    if (d2 > cfg.spoof_d2_high) {
      ++gnss_rejected_;
      return {false, d2, adaptive_sigma_a_, false};
    }

    bool inflated = false;
    if (d2 > cfg.maneuver_d2_low) {
      inflated = true;
      adaptive_sigma_a_ = std::min(
          cfg.max_sigma_a,
          adaptive_sigma_a_ + cfg.inflate_gain * std::sqrt(d2));
      if (d2 > cfg.chi2_gate) {
        // Bounded one-step process-uncertainty expansion for unmodeled high-jerk maneuver.
        const double extra_pos = 0.12 * (d2 / cfg.chi2_gate);
        const double extra_vel = 0.65 * (d2 / cfg.chi2_gate);
        Mat6 candP = P_;
        for (int i = 0; i < 3; ++i) {
          candP[i][i] += extra_pos;
          candP[i + 3][i + 3] += extra_vel;
        }
        std::array<std::array<double, 3>, 3> cand_S_inv{};
        double cand_d2 = 0.0;
        if (compute_d2(candP, cand_S_inv, cand_d2) && cand_d2 <= cfg.chi2_gate) {
          P_ = candP;
          S_inv = cand_S_inv;
          d2 = cand_d2;
        }
      }
    } else {
      adaptive_sigma_a_ = std::max(
          cfg.base_sigma_a,
          cfg.base_sigma_a + cfg.decay_beta * (adaptive_sigma_a_ - cfg.base_sigma_a));
    }

    if (d2 > cfg.chi2_gate) {
      ++gnss_rejected_;
      return {false, d2, adaptive_sigma_a_, inflated};
    }

    // K = P[:, 0:3] * S_inv (6x3)
    std::array<std::array<double, 3>, 6> K{};
    for (int i = 0; i < 6; ++i) {
      for (int j = 0; j < 3; ++j) {
        K[i][j] = P_[i][0] * S_inv[0][j] + P_[i][1] * S_inv[1][j] + P_[i][2] * S_inv[2][j];
      }
    }
    for (int i = 0; i < 6; ++i) {
      x_[i] += K[i][0] * innov[0] + K[i][1] * innov[1] + K[i][2] * innov[2];
    }

    Mat6 A{};
    for (int i = 0; i < 6; ++i) {
      for (int j = 0; j < 6; ++j) {
        A[i][j] = (i == j ? 1.0 : 0.0) - (j < 3 ? K[i][j] : 0.0);
      }
    }
    Mat6 AP{};
    for (int i = 0; i < 6; ++i) {
      for (int j = 0; j < 6; ++j) {
        double sum = 0.0;
        for (int k = 0; k < 6; ++k) {
          sum += A[i][k] * P_[k][j];
        }
        AP[i][j] = sum;
      }
    }
    Mat6 nextP{};
    for (int i = 0; i < 6; ++i) {
      for (int j = 0; j < 6; ++j) {
        double sum = 0.0;
        for (int k = 0; k < 6; ++k) {
          sum += AP[i][k] * A[j][k];
        }
        const double krk =
            r_var * (K[i][0] * K[j][0] + K[i][1] * K[j][1] + K[i][2] * K[j][2]);
        nextP[i][j] = sum + krk;
      }
    }
    symmetrize(nextP);
    P_ = nextP;
    ++gnss_accepted_;
    return {true, d2, adaptive_sigma_a_, inflated};
  }

 private:
  static void symmetrize(Mat6& m) noexcept {
    for (int i = 0; i < 6; ++i) {
      for (int j = i + 1; j < 6; ++j) {
        const double avg = 0.5 * (m[i][j] + m[j][i]);
        m[i][j] = avg;
        m[j][i] = avg;
      }
    }
  }

  static bool invert_3x3(
      const std::array<std::array<double, 3>, 3>& a,
      std::array<std::array<double, 3>, 3>& inv) noexcept {
    const double c00 = a[1][1] * a[2][2] - a[1][2] * a[2][1];
    const double c01 = -(a[1][0] * a[2][2] - a[1][2] * a[2][0]);
    const double c02 = a[1][0] * a[2][1] - a[1][1] * a[2][0];
    const double det = a[0][0] * c00 + a[0][1] * c01 + a[0][2] * c02;
    if (std::fabs(det) < 1e-18 || !std::isfinite(det)) {
      return false;
    }
    const double inv_det = 1.0 / det;
    inv[0][0] = c00 * inv_det;
    inv[0][1] = -(a[0][1] * a[2][2] - a[0][2] * a[2][1]) * inv_det;
    inv[0][2] = (a[0][1] * a[1][2] - a[0][2] * a[1][1]) * inv_det;
    inv[1][0] = c01 * inv_det;
    inv[1][1] = (a[0][0] * a[2][2] - a[0][2] * a[2][0]) * inv_det;
    inv[1][2] = -(a[0][0] * a[1][2] - a[0][2] * a[1][0]) * inv_det;
    inv[2][0] = c02 * inv_det;
    inv[2][1] = -(a[0][0] * a[2][1] - a[0][1] * a[2][0]) * inv_det;
    inv[2][2] = (a[0][0] * a[1][1] - a[0][1] * a[1][0]) * inv_det;
    return true;
  }

  Vec6 x_{};
  Mat6 P_{};
  std::uint64_t gnss_accepted_{0};
  std::uint64_t gnss_rejected_{0};
  double adaptive_sigma_a_{0.35};
};

}  // namespace edge_vio
