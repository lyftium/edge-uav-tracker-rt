#include "vio_ekf_core.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

double percentile(std::vector<double>& values, double q) {
  if (values.empty()) {
    return 0.0;
  }
  const std::size_t idx =
      static_cast<std::size_t>(std::clamp(q, 0.0, 1.0) * static_cast<double>(values.size() - 1));
  return values[idx];
}

struct SampleStep {
  double px, py, pz;
  double baro_m;
  double gx, gy, gz;
  bool spoofed;
  bool maneuver;
};

}  // namespace

int main(int argc, char** argv) {
  std::string out_path;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--out" && i + 1 < argc) {
      out_path = argv[++i];
    }
  }

  constexpr int total_steps = 600;
  constexpr double dt = 0.05;
  constexpr double sigma_a_base = 0.80;
  constexpr double sigma_baro = 0.30;
  constexpr double sigma_gnss = 0.45;
  constexpr double chi2_gate = 11.345;

  std::mt19937_64 rng(20261230ULL);
  std::normal_distribution<double> n_baro(0.0, sigma_baro);
  std::normal_distribution<double> n_gnss(0.0, sigma_gnss);

  std::vector<SampleStep> trace;
  trace.reserve(total_steps);

  double px = 0.0, py = 0.0, pz = 20.0;
  double vx = 6.0, vy = 0.0, vz = 0.0;
  int spoof_steps = 0;
  int maneuver_steps = 0;

  for (int step = 0; step < total_steps; ++step) {
    const double t = static_cast<double>(step) * dt;
    const bool m1 = (step >= 60 && step < 120);
    const bool m2 = (step >= 220 && step < 280);
    const bool m3 = (step >= 420 && step < 480);
    const bool maneuver = m1 || m2 || m3;

    // 3 unmodeled high-jerk lateral/vertical maneuver bursts (no IMU accel feed to CV EKF).
    double ax = 0.25 * std::sin(0.2 * t);
    double ay = 0.20 * std::cos(0.2 * t);
    double az = 0.05 * std::sin(0.15 * t);
    if (m1) {
      ax += 6.5;
      ay += 5.5;
    } else if (m2) {
      ax -= 7.2;
      ay += 5.8;
    } else if (m3) {
      ax += 6.8;
      ay -= 6.2;
    }

    px += vx * dt + 0.5 * ax * dt * dt;
    py += vy * dt + 0.5 * ay * dt * dt;
    pz += vz * dt + 0.5 * az * dt * dt;
    vx += ax * dt;
    vy += ay * dt;
    vz += az * dt;

    // 4 GNSS spoofing bursts (15 m and 45 m jumps, non-overlapping with clean maneuvers).
    const bool s1 = (step >= 140 && step < 180);  // +15 m
    const bool s2 = (step >= 300 && step < 340);  // +45 m
    const bool s3 = (step >= 360 && step < 400);  // -15 m
    const bool s4 = (step >= 510 && step < 550);  // +45 m
    const bool spoofed = s1 || s2 || s3 || s4;
    if (spoofed) ++spoof_steps;
    if (maneuver) ++maneuver_steps;

    double bias_x = 0.0, bias_y = 0.0;
    if (s1) { bias_x = 15.0; bias_y = -6.0; }
    if (s2) { bias_x = 45.0; bias_y = 18.0; }
    if (s3) { bias_x = -15.0; bias_y = 8.0; }
    if (s4) { bias_x = 45.0; bias_y = -20.0; }

    trace.push_back({
        px, py, pz,
        pz + n_baro(rng),
        px + n_gnss(rng) + bias_x,
        py + n_gnss(rng) + bias_y,
        pz + n_gnss(rng),
        spoofed,
        maneuver,
    });
  }

  edge_vio::AdaptiveGateConfig cfg{};
  cfg.base_sigma_a = sigma_a_base;
  cfg.max_sigma_a = 8.0;
  cfg.maneuver_d2_low = 5.5;
  cfg.spoof_d2_high = 64.0;
  cfg.inflate_gain = 0.55;
  cfg.decay_beta = 0.88;
  cfg.chi2_gate = chi2_gate;

  auto run_eval = [&](bool use_gate, bool adaptive, int& spoof_rej, int& clean_fp, int& man_fp, double& rmse_m) {
    edge_vio::SpoofGatedEkf6 ekf{};
    ekf.set_state({0.0, 0.0, 20.0, 6.0, 0.0, 0.0});
    spoof_rej = 0;
    clean_fp = 0;
    man_fp = 0;
    double sq_err = 0.0;
    for (const auto& s : trace) {
      if (adaptive) {
        ekf.predict_adaptive(0.0, 0.0, 0.0, dt);
      } else {
        ekf.predict(0.0, 0.0, 0.0, dt, sigma_a_base);
      }
      ekf.update_baro(s.baro_m, sigma_baro);
      bool accepted = true;
      if (adaptive) {
        accepted = ekf.update_gnss_adaptive(s.gx, s.gy, s.gz, sigma_gnss, cfg).accepted;
      } else {
        accepted = ekf.update_gnss(s.gx, s.gy, s.gz, sigma_gnss, use_gate ? chi2_gate : 1e12).accepted;
      }
      if (s.spoofed && !accepted) {
        ++spoof_rej;
      } else if (!s.spoofed && !accepted) {
        ++clean_fp;
        if (s.maneuver) ++man_fp;
      }
      const auto& st = ekf.state();
      const double ex = st[0] - s.px;
      const double ey = st[1] - s.py;
      const double ez = st[2] - s.pz;
      sq_err += ex * ex + ey * ey + ez * ez;
    }
    rmse_m = std::sqrt(sq_err / static_cast<double>(trace.size()));
  };

  int ug_sr = 0, ug_fp = 0, ug_mfp = 0;
  int st_sr = 0, st_fp = 0, st_mfp = 0;
  int ad_sr = 0, ad_fp = 0, ad_mfp = 0;
  double ug_rmse = 0.0, st_rmse = 0.0, ad_rmse = 0.0;

  run_eval(false, false, ug_sr, ug_fp, ug_mfp, ug_rmse);
  run_eval(true, false, st_sr, st_fp, st_mfp, st_rmse);
  run_eval(true, true, ad_sr, ad_fp, ad_mfp, ad_rmse);

  const int clean_steps = total_steps - spoof_steps;

  // Latency microbenchmark (2,000 timed iterations each).
  constexpr int bench_iters = 2000;
  std::vector<double> st_us, ad_us;
  st_us.reserve(bench_iters);
  ad_us.reserve(bench_iters);

  edge_vio::SpoofGatedEkf6 st_ekf{}, ad_ekf{};
  st_ekf.set_state({0.0, 0.0, 20.0, 6.0, 0.0, 0.0});
  ad_ekf.set_state({0.0, 0.0, 20.0, 6.0, 0.0, 0.0});
  volatile double sink = 0.0;

  for (int i = 0; i < bench_iters; ++i) {
    const auto& s = trace[static_cast<std::size_t>(i % total_steps)];
    const auto t0 = std::chrono::steady_clock::now();
    st_ekf.predict(0.0, 0.0, 0.0, dt, sigma_a_base);
    st_ekf.update_baro(s.baro_m, sigma_baro);
    const auto r = st_ekf.update_gnss(s.gx, s.gy, s.gz, sigma_gnss, chi2_gate);
    const auto t1 = std::chrono::steady_clock::now();
    sink += r.mahalanobis_d2;
    st_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
  }
  for (int i = 0; i < bench_iters; ++i) {
    const auto& s = trace[static_cast<std::size_t>(i % total_steps)];
    const auto t0 = std::chrono::steady_clock::now();
    ad_ekf.predict_adaptive(0.0, 0.0, 0.0, dt);
    ad_ekf.update_baro(s.baro_m, sigma_baro);
    const auto r = ad_ekf.update_gnss_adaptive(s.gx, s.gy, s.gz, sigma_gnss, cfg);
    const auto t1 = std::chrono::steady_clock::now();
    sink += r.mahalanobis_d2;
    ad_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
  }
  std::sort(st_us.begin(), st_us.end());
  std::sort(ad_us.begin(), ad_us.end());
  (void)sink;

  std::cout << std::fixed << std::setprecision(4)
            << "ungated_ekf:     rmse=" << ug_rmse << " m | spoof_rej=" << ug_sr << "/" << spoof_steps << " | clean_fp=" << ug_fp << "/" << clean_steps << "\n"
            << "static_chi2_ekf: rmse=" << st_rmse << " m | spoof_rej=" << st_sr << "/" << spoof_steps << " | clean_fp=" << st_fp << "/" << clean_steps << " (maneuver_fp=" << st_mfp << ") | p50=" << percentile(st_us, 0.50) << " us\n"
            << "adaptive_q_ekf:  rmse=" << ad_rmse << " m | spoof_rej=" << ad_sr << "/" << spoof_steps << " | clean_fp=" << ad_fp << "/" << clean_steps << " (maneuver_fp=" << ad_mfp << ") | p50=" << percentile(ad_us, 0.50) << " us\n";

  // Hard engineering invariants.
  assert(st_sr == spoof_steps);
  assert(ad_sr == spoof_steps);
  assert(ad_fp < st_fp);
  assert(ad_rmse < st_rmse);
  assert(ad_rmse < ug_rmse);
  assert(percentile(ad_us, 0.50) < 2.0);

  if (!out_path.empty()) {
    std::ostringstream js;
    js << std::fixed << std::setprecision(4);
    js << "{\n"
       << "  \"benchmark\": \"cpp17_adaptive_q_ekf_ablation\",\n"
       << "  \"seed\": 20261230,\n"
       << "  \"total_steps\": " << total_steps << ",\n"
       << "  \"dt_s\": " << dt << ",\n"
       << "  \"spoof_steps\": " << spoof_steps << ",\n"
       << "  \"clean_steps\": " << clean_steps << ",\n"
       << "  \"maneuver_steps\": " << maneuver_steps << ",\n"
       << "  \"config\": {\n"
       << "    \"base_sigma_a\": " << cfg.base_sigma_a << ",\n"
       << "    \"max_sigma_a\": " << cfg.max_sigma_a << ",\n"
       << "    \"maneuver_d2_low\": " << cfg.maneuver_d2_low << ",\n"
       << "    \"spoof_d2_high\": " << cfg.spoof_d2_high << ",\n"
       << "    \"chi2_gate\": " << cfg.chi2_gate << "\n"
       << "  },\n"
       << "  \"filters\": {\n"
       << "    \"ungated_ekf\": {\n"
       << "      \"position_rmse_m\": " << ug_rmse << ",\n"
       << "      \"spoof_rejected\": " << ug_sr << ",\n"
       << "      \"spoof_rejection_rate\": " << (static_cast<double>(ug_sr) / spoof_steps) << ",\n"
       << "      \"clean_false_rejects\": " << ug_fp << ",\n"
       << "      \"clean_fp_rate\": " << (static_cast<double>(ug_fp) / clean_steps) << "\n"
       << "    },\n"
       << "    \"static_chi2_ekf\": {\n"
       << "      \"position_rmse_m\": " << st_rmse << ",\n"
       << "      \"spoof_rejected\": " << st_sr << ",\n"
       << "      \"spoof_rejection_rate\": " << (static_cast<double>(st_sr) / spoof_steps) << ",\n"
       << "      \"clean_false_rejects\": " << st_fp << ",\n"
       << "      \"clean_fp_rate\": " << (static_cast<double>(st_fp) / clean_steps) << ",\n"
       << "      \"maneuver_false_rejects\": " << st_mfp << ",\n"
       << "      \"latency_p50_us\": " << percentile(st_us, 0.50) << ",\n"
       << "      \"latency_p95_us\": " << percentile(st_us, 0.95) << ",\n"
       << "      \"latency_p99_us\": " << percentile(st_us, 0.99) << "\n"
       << "    },\n"
       << "    \"adaptive_q_ekf\": {\n"
       << "      \"position_rmse_m\": " << ad_rmse << ",\n"
       << "      \"spoof_rejected\": " << ad_sr << ",\n"
       << "      \"spoof_rejection_rate\": " << (static_cast<double>(ad_sr) / spoof_steps) << ",\n"
       << "      \"clean_false_rejects\": " << ad_fp << ",\n"
       << "      \"clean_fp_rate\": " << (static_cast<double>(ad_fp) / clean_steps) << ",\n"
       << "      \"maneuver_false_rejects\": " << ad_mfp << ",\n"
       << "      \"latency_p50_us\": " << percentile(ad_us, 0.50) << ",\n"
       << "      \"latency_p95_us\": " << percentile(ad_us, 0.95) << ",\n"
       << "      \"latency_p99_us\": " << percentile(ad_us, 0.99) << "\n"
       << "    }\n"
       << "  },\n"
       << "  \"limitations\": [\n"
       << "    \"Synthetic 20 Hz trajectory with unmodeled lateral/vertical acceleration bursts (no IMU feed) and 15 m / 45 m spoof jumps; not flight hardware.\",\n"
       << "    \"Small gradual spoof ramps (< spoof_d2_high) require multi-hypothesis or IMU-aided preintegration to prevent slow drift.\"\n"
       << "  ]\n"
       << "}\n";
    std::ofstream f(out_path);
    f << js.str();
  }
  return 0;
}
