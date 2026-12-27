#include "vio_ekf_core.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdlib>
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

}  // namespace

int main(int argc, char** argv) {
  std::string out_path;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--out" && i + 1 < argc) {
      out_path = argv[++i];
    }
  }

  std::mt19937_64 rng(20261227ULL);
  const edge_vio::CameraIntrinsics cam{};

  // 1. Brown-Conrady undistortion round-trip (n = 100 3D points).
  std::uniform_real_distribution<double> xy_dist(-6.0, 6.0);
  std::uniform_real_distribution<double> z_dist(12.0, 40.0);
  double sum_sq_px = 0.0;
  double max_err_px = 0.0;
  for (int i = 0; i < 100; ++i) {
    const double x = xy_dist(rng);
    const double y = xy_dist(rng);
    const double z = z_dist(rng);
    const edge_vio::Vec2 pix = cam.project_distorted(x, y, z);
    const edge_vio::Vec2 norm = cam.undistort_pixel(pix.x, pix.y);
    const double ex = (norm.x - x / z) * cam.fx;
    const double ey = (norm.y - y / z) * cam.fy;
    const double err = std::hypot(ex, ey);
    sum_sq_px += err * err;
    max_err_px = std::max(max_err_px, err);
  }
  const double undistort_rmse_px = std::sqrt(sum_sq_px / 100.0);
  assert(undistort_rmse_px < 1e-6);
  assert(max_err_px < 1e-5);

  // 2. Calibrated stereo triangulation (B = 0.12 m, fx = 721.5377, depths 5..80 m).
  constexpr double baseline_m = 0.12;
  constexpr double sigma_disp_px = 0.25;
  std::normal_distribution<double> disp_noise(0.0, sigma_disp_px);
  std::uniform_real_distribution<double> depth_dist(5.0, 80.0);
  double exact_sq = 0.0;
  double noisy_sq = 0.0;
  int within_2sigma = 0;
  for (int i = 0; i < 100; ++i) {
    const double z_true = depth_dist(rng);
    const double x_true = xy_dist(rng) * (z_true / 25.0);
    const double y_true = xy_dist(rng) * (z_true / 25.0);
    const double u_left = cam.fx * (x_true / z_true) + cam.cx;
    const double v_left = cam.fy * (y_true / z_true) + cam.cy;
    const double disp_true = (cam.fx * baseline_m) / z_true;
    const double u_right = u_left - disp_true;

    const auto exact = edge_vio::triangulate_stereo(
        u_left, v_left, u_right, cam.fx, cam.fy, cam.cx, cam.cy, baseline_m, sigma_disp_px);
    assert(exact.valid);
    const double dx = exact.point_cam.x - x_true;
    const double dy = exact.point_cam.y - y_true;
    const double dz = exact.point_cam.z - z_true;
    exact_sq += dx * dx + dy * dy + dz * dz;

    const double u_right_noisy = u_left - std::max(0.1, disp_true + disp_noise(rng));
    const auto noisy = edge_vio::triangulate_stereo(
        u_left, v_left, u_right_noisy, cam.fx, cam.fy, cam.cx, cam.cy, baseline_m, sigma_disp_px);
    assert(noisy.valid);
    const double err_z = noisy.point_cam.z - z_true;
    noisy_sq += err_z * err_z;
    if (std::fabs(err_z) <= 2.0 * noisy.sigma_z_m) {
      ++within_2sigma;
    }
  }
  const auto invalid_stereo = edge_vio::triangulate_stereo(
      600.0, 200.0, 600.0, cam.fx, cam.fy, cam.cx, cam.cy, baseline_m, sigma_disp_px);
  assert(!invalid_stereo.valid);
  const double stereo_exact_rmse_m = std::sqrt(exact_sq / 100.0);
  const double stereo_noisy_rmse_m = std::sqrt(noisy_sq / 100.0);
  const double stereo_2sigma_rate = static_cast<double>(within_2sigma) / 100.0;
  assert(stereo_exact_rmse_m < 1e-9);
  assert(stereo_2sigma_rate >= 0.85);

  // 3. 600-step 20 Hz UAV trajectory under +45 m GNSS spoofing on steps 200..399.
  constexpr int total_steps = 600;
  constexpr double dt = 0.05;
  constexpr double sigma_a = 0.35;
  constexpr double sigma_baro = 0.30;
  constexpr double sigma_flow = 0.25;
  constexpr double sigma_gnss = 1.00;
  constexpr double spoof_bias_m = 45.0;

  std::normal_distribution<double> n_acc(0.0, 0.20);
  std::normal_distribution<double> n_baro(0.0, sigma_baro);
  std::normal_distribution<double> n_flow(0.0, sigma_flow);
  std::normal_distribution<double> n_gnss(0.0, sigma_gnss);

  edge_vio::SpoofGatedEkf6 ekf_gated{};
  edge_vio::SpoofGatedEkf6 ekf_ungated{};
  ekf_gated.set_state({0.0, 0.0, 50.0, 12.0, 0.0, 0.0});
  ekf_ungated.set_state({0.0, 0.0, 50.0, 12.0, 0.0, 0.0});

  double px = 0.0, py = 0.0, pz = 50.0;
  double vx = 12.0, vy = 0.0, vz = 0.0;
  int spoof_rejected = 0;
  int false_rejects = 0;
  double gated_sq = 0.0;
  double ungated_sq = 0.0;

  for (int step = 0; step < total_steps; ++step) {
    const double t = static_cast<double>(step) * dt;
    const double ax_true = 0.4 * std::sin(0.25 * t);
    const double ay_true = 0.8 * std::cos(0.20 * t);
    const double az_true = 0.1 * std::sin(0.15 * t);

    px += vx * dt + 0.5 * ax_true * dt * dt;
    py += vy * dt + 0.5 * ay_true * dt * dt;
    pz += vz * dt + 0.5 * az_true * dt * dt;
    vx += ax_true * dt;
    vy += ay_true * dt;
    vz += az_true * dt;

    const double ax_m = ax_true + n_acc(rng);
    const double ay_m = ay_true + n_acc(rng);
    const double az_m = az_true + n_acc(rng);
    const double baro_m = pz + n_baro(rng);
    const double flow_x = vx + n_flow(rng);
    const double flow_y = vy + n_flow(rng);
    const bool spoofed = (step >= 200 && step < 400);
    const double gx = px + n_gnss(rng) + (spoofed ? spoof_bias_m : 0.0);
    const double gy = py + n_gnss(rng) + (spoofed ? -0.5 * spoof_bias_m : 0.0);
    const double gz = pz + n_gnss(rng);

    ekf_gated.predict(ax_m, ay_m, az_m, dt, sigma_a);
    ekf_gated.update_baro(baro_m, sigma_baro);
    ekf_gated.update_optflow(flow_x, flow_y, sigma_flow);
    const auto g_res = ekf_gated.update_gnss(gx, gy, gz, sigma_gnss, 11.345);
    if (spoofed && !g_res.accepted) {
      ++spoof_rejected;
    } else if (!spoofed && !g_res.accepted) {
      ++false_rejects;
    }

    ekf_ungated.predict(ax_m, ay_m, az_m, dt, sigma_a);
    ekf_ungated.update_baro(baro_m, sigma_baro);
    ekf_ungated.update_optflow(flow_x, flow_y, sigma_flow);
    (void)ekf_ungated.update_gnss(gx, gy, gz, sigma_gnss, 1e12);

    const auto& sg = ekf_gated.state();
    const auto& su = ekf_ungated.state();
    const double eg_x = sg[0] - px;
    const double eg_y = sg[1] - py;
    const double eg_z = sg[2] - pz;
    gated_sq += eg_x * eg_x + eg_y * eg_y + eg_z * eg_z;

    const double eu_x = su[0] - px;
    const double eu_y = su[1] - py;
    const double eu_z = su[2] - pz;
    ungated_sq += eu_x * eu_x + eu_y * eu_y + eu_z * eu_z;
  }

  const double gated_pos_rmse_m = std::sqrt(gated_sq / static_cast<double>(total_steps));
  const double ungated_pos_rmse_m = std::sqrt(ungated_sq / static_cast<double>(total_steps));
  assert(spoof_rejected >= 198);
  assert(false_rejects <= 10);
  assert(gated_pos_rmse_m < 3.0);
  assert(ungated_pos_rmse_m > 15.0);

  // 4. Hot-loop latency microbenchmark (warmup 200, timed 2,000 iterations).
  // One iteration = 1 undistort + 1 stereo triangulate + 1 EKF predict/baro/optflow/GNSS update.
  edge_vio::SpoofGatedEkf6 ekf_bench{};
  ekf_bench.set_state({0.0, 0.0, 50.0, 10.0, 0.0, 0.0});
  volatile double sink = 0.0;
  for (int i = 0; i < 200; ++i) {
    const auto u = cam.undistort_pixel(720.0, 210.0);
    const auto s = edge_vio::triangulate_stereo(
        720.0, 210.0, 714.0, cam.fx, cam.fy, cam.cx, cam.cy, baseline_m, sigma_disp_px);
    ekf_bench.predict(0.1, -0.05, 0.02, dt, sigma_a);
    ekf_bench.update_baro(50.0, sigma_baro);
    ekf_bench.update_optflow(10.0, 0.0, sigma_flow);
    (void)ekf_bench.update_gnss(ekf_bench.state()[0], ekf_bench.state()[1], 50.0, sigma_gnss);
    sink += u.x + s.point_cam.z;
  }
  std::vector<double> lat_us;
  lat_us.reserve(2000);
  for (int i = 0; i < 2000; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    const auto u = cam.undistort_pixel(720.0 + 0.01 * (i % 10), 210.0);
    const auto s = edge_vio::triangulate_stereo(
        720.0, 210.0, 714.0, cam.fx, cam.fy, cam.cx, cam.cy, baseline_m, sigma_disp_px);
    ekf_bench.predict(0.1, -0.05, 0.02, dt, sigma_a);
    ekf_bench.update_baro(50.0, sigma_baro);
    ekf_bench.update_optflow(10.0, 0.0, sigma_flow);
    (void)ekf_bench.update_gnss(ekf_bench.state()[0], ekf_bench.state()[1], 50.0, sigma_gnss);
    const auto t1 = std::chrono::steady_clock::now();
    sink += u.x + s.point_cam.z;
    const double us =
        std::chrono::duration<double, std::micro>(t1 - t0).count();
    lat_us.push_back(us);
  }
  (void)sink;
  std::sort(lat_us.begin(), lat_us.end());
  const double p50_us = percentile(lat_us, 0.50);
  const double p95_us = percentile(lat_us, 0.95);
  const double p99_us = percentile(lat_us, 0.99);

  std::ostringstream oss;
  oss << std::fixed;
  oss << "{\n";
  oss << "  \"schema\": \"edge_uav_tracker.cpp_vio_ekf_receipt.v1\",\n";
  oss << "  \"compiler\": \"c++17 -O3 -Wall -Wextra -Werror\",\n";
  oss << "  \"seed\": 20261227,\n";
  oss << "  \"synthetic_cpu_only\": true,\n";
  oss << "  \"undistortion\": {\n";
  oss << "    \"n_points\": 100,\n";
  oss << std::scientific << std::setprecision(3);
  oss << "    \"rmse_px\": " << undistort_rmse_px << ",\n";
  oss << "    \"max_err_px\": " << max_err_px << "\n";
  oss << "  },\n";
  oss << "  \"stereo_triangulation\": {\n";
  oss << "    \"n_points\": 100,\n";
  oss << std::fixed << std::setprecision(2);
  oss << "    \"baseline_m\": " << baseline_m << ",\n";
  oss << std::setprecision(4);
  oss << "    \"fx_px\": " << cam.fx << ",\n";
  oss << std::setprecision(2);
  oss << "    \"sigma_disp_px\": " << sigma_disp_px << ",\n";
  oss << std::scientific << std::setprecision(3);
  oss << "    \"exact_rmse_m\": " << stereo_exact_rmse_m << ",\n";
  oss << std::fixed << std::setprecision(3);
  oss << "    \"noisy_depth_rmse_m\": " << stereo_noisy_rmse_m << ",\n";
  oss << "    \"within_2sigma_rate\": " << stereo_2sigma_rate << ",\n";
  oss << "    \"zero_disparity_rejected\": true\n";
  oss << "  },\n";
  oss << "  \"gnss_spoof_gated_ekf\": {\n";
  oss << "    \"steps\": " << total_steps << ",\n";
  oss << "    \"rate_hz\": 20,\n";
  oss << "    \"spoof_steps\": 200,\n";
  oss << "    \"spoof_bias_m\": " << std::setprecision(1) << spoof_bias_m << ",\n";
  oss << "    \"chi2_gate\": 11.345,\n";
  oss << "    \"spoof_rejected\": " << spoof_rejected << ",\n";
  oss << "    \"clean_steps\": 400,\n";
  oss << "    \"false_rejects\": " << false_rejects << ",\n";
  oss << std::setprecision(3);
  oss << "    \"gated_pos_rmse_m\": " << gated_pos_rmse_m << ",\n";
  oss << "    \"ungated_pos_rmse_m\": " << ungated_pos_rmse_m << "\n";
  oss << "  },\n";
  oss << "  \"step_latency_us\": {\n";
  oss << "    \"timed_iters\": 2000,\n";
  oss << "    \"workload\": \"1 undistort + 1 stereo triangulate + 1 EKF predict/baro/optflow/GNSS update\",\n";
  oss << std::setprecision(3);
  oss << "    \"p50\": " << p50_us << ",\n";
  oss << "    \"p95\": " << p95_us << ",\n";
  oss << "    \"p99\": " << p99_us << "\n";
  oss << "  },\n";
  oss << "  \"limits\": \"Synthetic CPU microbenchmark only; not flight-recorded imagery or embedded flight hardware.\"\n";
  oss << "}\n";

  const std::string json_out = oss.str();
  std::cout << json_out;

  if (!out_path.empty()) {
    std::ofstream f(out_path);
    if (!f) {
      std::cerr << "Failed to open output path: " << out_path << "\n";
      return 1;
    }
    f << json_out;
  }
  return 0;
}
