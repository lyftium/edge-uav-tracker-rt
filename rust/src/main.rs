//! Zero-dependency Rust real-time core: 2D Constant-Velocity Kalman + exact O(n^3) Hungarian matcher
//! + Brown-Conrady camera undistortion & optical obstruction detection.

#![forbid(unsafe_code)]

use std::time::Instant;

#[derive(Clone, Copy, Debug)]
struct BBox {
    x1: f64,
    y1: f64,
    x2: f64,
    y2: f64,
}

fn bbox_iou(a: BBox, b: BBox) -> f64 {
    let ix1 = a.x1.max(b.x1);
    let iy1 = a.y1.max(b.y1);
    let ix2 = a.x2.min(b.x2);
    let iy2 = a.y2.min(b.y2);
    let iw = (ix2 - ix1).max(0.0);
    let ih = (iy2 - iy1).max(0.0);
    let inter = iw * ih;
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (a.x2 - a.x1).max(0.0) * (a.y2 - a.y1).max(0.0);
    let area_b = (b.x2 - b.x1).max(0.0) * (b.y2 - b.y1).max(0.0);
    let denom = area_a + area_b - inter;
    if denom > 0.0 { inter / denom } else { 0.0 }
}

fn linear_sum_assignment(cost: &[Vec<f64>]) -> Vec<(usize, usize)> {
    let n_rows = cost.len();
    if n_rows == 0 {
        return vec![];
    }
    let n_cols = cost[0].len();
    if n_cols == 0 {
        return vec![];
    }

    let (mat, n, m, transposed) = if n_rows > n_cols {
        let mut t = vec![vec![0.0; n_rows]; n_cols];
        for r in 0..n_rows {
            for c in 0..n_cols {
                t[c][r] = cost[r][c];
            }
        }
        (t, n_cols, n_rows, true)
    } else {
        (cost.to_vec(), n_rows, n_cols, false)
    };

    let mut u = vec![0.0; n + 1];
    let mut v = vec![0.0; m + 1];
    let mut p = vec![0usize; m + 1];
    let mut way = vec![0usize; m + 1];

    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv = vec![f64::INFINITY; m + 1];
        let mut used = vec![false; m + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = f64::INFINITY;
            let mut j1 = 0usize;
            for j in 1..=m {
                if !used[j] {
                    let cur = mat[i0 - 1][j - 1] - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for j in 0..=m {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }

    let mut out = Vec::new();
    for j in 1..=m {
        if p[j] > 0 {
            let (r, c) = (p[j] - 1, j - 1);
            out.push(if transposed { (c, r) } else { (r, c) });
        }
    }
    out.sort_unstable();
    out
}

#[derive(Clone, Copy, Debug)]
struct AxisKf {
    pos: f64,
    vel: f64,
    p00: f64,
    p01: f64,
    p11: f64,
}

impl AxisKf {
    fn new(pos: f64) -> Self {
        Self { pos, vel: 0.0, p00: 25.0, p01: 0.0, p11: 100.0 }
    }
    fn predict(&mut self, dt: f64, q_pos: f64, q_vel: f64) -> f64 {
        self.pos += self.vel * dt;
        let p00 = self.p00 + 2.0 * dt * self.p01 + dt * dt * self.p11 + q_pos;
        let p01 = self.p01 + dt * self.p11;
        let p11 = self.p11 + q_vel;
        self.p00 = p00;
        self.p01 = p01;
        self.p11 = p11;
        self.pos
    }
    fn update(&mut self, z: f64, r_meas: f64) -> f64 {
        let y = z - self.pos;
        let s = self.p00 + r_meas;
        let k0 = self.p00 / s;
        let k1 = self.p01 / s;
        self.pos += k0 * y;
        self.vel += k1 * y;
        let p00 = ((1.0 - k0) * self.p00).max(1e-6);
        let p01 = (1.0 - k0) * self.p01;
        let p11 = (self.p11 - k1 * self.p01).max(1e-6);
        self.p00 = p00;
        self.p01 = p01;
        self.p11 = p11;
        self.pos
    }
}

#[derive(Clone, Copy, Debug)]
struct CameraIntrinsics {
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
    k1: f64,
    k2: f64,
    p1: f64,
    p2: f64,
    k3: f64,
}

impl CameraIntrinsics {
    fn project_distorted(&self, x_n: f64, y_n: f64) -> (f64, f64) {
        let r2 = x_n * x_n + y_n * y_n;
        let r4 = r2 * r2;
        let r6 = r4 * r2;
        let radial = 1.0 + self.k1 * r2 + self.k2 * r4 + self.k3 * r6;
        let dx = 2.0 * self.p1 * x_n * y_n + self.p2 * (r2 + 2.0 * x_n * x_n);
        let dy = self.p1 * (r2 + 2.0 * y_n * y_n) + 2.0 * self.p2 * x_n * y_n;
        let xd = x_n * radial + dx;
        let yd = y_n * radial + dy;
        (self.fx * xd + self.cx, self.fy * yd + self.cy)
    }

    fn undistort_pixel(&self, u: f64, v: f64, max_iter: usize, tol: f64) -> (f64, f64) {
        let xd = (u - self.cx) / self.fx;
        let yd = (v - self.cy) / self.fy;
        let (mut xn, mut yn) = (xd, yd);
        for _ in 0..max_iter {
            let r2 = xn * xn + yn * yn;
            let r4 = r2 * r2;
            let r6 = r4 * r2;
            let radial = 1.0 + self.k1 * r2 + self.k2 * r4 + self.k3 * r6;
            if radial.abs() < 1e-9 {
                break;
            }
            let dx = 2.0 * self.p1 * xn * yn + self.p2 * (r2 + 2.0 * xn * xn);
            let dy = self.p1 * (r2 + 2.0 * yn * yn) + 2.0 * self.p2 * xn * yn;
            let xn_next = (xd - dx) / radial;
            let yn_next = (yd - dy) / radial;
            let step = ((xn_next - xn).powi(2) + (yn_next - yn).powi(2)).sqrt();
            xn = xn_next;
            yn = yn_next;
            if step < tol {
                break;
            }
        }
        (xn, yn)
    }
}

#[derive(Clone, Copy, Debug)]
struct ObstructionResult {
    obstructed: bool,
    #[allow(dead_code)]
    contrast_std: f64,
    #[allow(dead_code)]
    edge_energy: f64,
    #[allow(dead_code)]
    dark_fraction: f64,
    #[allow(dead_code)]
    low_contrast_cells: usize,
    #[allow(dead_code)]
    total_cells: usize,
}

fn slice_std(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let var = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
    var.sqrt()
}

fn detect_optical_obstruction(gray: &[f64], width: usize, height: usize, grid: usize) -> ObstructionResult {
    let total = width * height;
    let dark_count = gray.iter().filter(|&&v| v < 20.0).count();
    let sat_count = gray.iter().filter(|&&v| v >= 245.0).count();
    let dark_fraction = if total > 0 { dark_count as f64 / total as f64 } else { 0.0 };
    let sat_fraction = if total > 0 { sat_count as f64 / total as f64 } else { 0.0 };
    let contrast_std = slice_std(gray);

    let mut edge_sum = 0.0;
    let mut edge_cnt = 0usize;
    let mut lap_vals = Vec::with_capacity(height.saturating_sub(2) * width.saturating_sub(2));
    for y in 1..height.saturating_sub(1) {
        for x in 1..width.saturating_sub(1) {
            let c = gray[y * width + x];
            let l = gray[y * width + (x - 1)];
            let r = gray[y * width + (x + 1)];
            let u = gray[(y - 1) * width + x];
            let d = gray[(y + 1) * width + x];
            edge_sum += (r - l).abs() + (d - u).abs();
            edge_cnt += 1;
            lap_vals.push(4.0 * c - u - d - l - r);
        }
    }
    let edge_energy = if edge_cnt > 0 { edge_sum / edge_cnt as f64 } else { 0.0 };
    let lap_std = slice_std(&lap_vals);
    let lap_var = lap_std * lap_std;

    let cells = grid.max(1);
    let cell_h = (height / cells).max(1);
    let cell_w = (width / cells).max(1);
    let mut low_contrast_cells = 0usize;
    let mut total_cells = 0usize;
    let mut cell_stds = Vec::with_capacity(cells * cells);
    let mut buf = Vec::with_capacity(cell_h * cell_w);
    for gy in 0..cells {
        let y0 = gy * cell_h;
        let y1 = if gy + 1 == cells { height } else { (y0 + cell_h).min(height) };
        for gx in 0..cells {
            let x0 = gx * cell_w;
            let x1 = if gx + 1 == cells { width } else { (x0 + cell_w).min(width) };
            buf.clear();
            for y in y0..y1 {
                for x in x0..x1 {
                    buf.push(gray[y * width + x]);
                }
            }
            let s = slice_std(&buf);
            if s < 8.0 {
                low_contrast_cells += 1;
            }
            cell_stds.push(s);
            total_cells += 1;
        }
    }
    let max_cs = cell_stds.iter().copied().fold(0.0_f64, f64::max);
    let min_cs = cell_stds.iter().copied().fold(f64::INFINITY, f64::min);
    let min_ratio = if max_cs > 1e-6 { min_cs / max_cs } else { 1.0 };

    let obstructed = dark_fraction >= 0.65
        || sat_fraction >= 0.55
        || (min_ratio < 0.18 && max_cs >= 15.0)
        || lap_var < 35.0;

    ObstructionResult {
        obstructed,
        contrast_std,
        edge_energy,
        dark_fraction,
        low_contrast_cells,
        total_cells,
    }
}

struct Lcg(u64);

impl Lcg {
    fn next_f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }
}

fn make_textured_frame(width: usize, height: usize, rng: &mut Lcg) -> Vec<f64> {
    let mut out = Vec::with_capacity(width * height);
    for y in 0..height {
        for x in 0..width {
            let checker = if ((x / 2) + (y / 2)) % 2 == 0 { 175.0 } else { 75.0 };
            let noise = rng.range(-12.0, 12.0);
            out.push((checker + noise).clamp(0.0, 255.0));
        }
    }
    out
}

fn box_blur_frame(src: &[f64], width: usize, height: usize, passes: usize) -> Vec<f64> {
    let mut cur = src.to_vec();
    let mut nxt = vec![0.0; width * height];
    for _ in 0..passes {
        for y in 0..height {
            for x in 0..width {
                let mut acc = 0.0;
                let mut cnt = 0.0;
                for dy in -1i32..=1 {
                    let yy = y as i32 + dy;
                    if yy >= 0 && yy < height as i32 {
                        for dx in -1i32..=1 {
                            let xx = x as i32 + dx;
                            if xx >= 0 && xx < width as i32 {
                                acc += cur[yy as usize * width + xx as usize];
                                cnt += 1.0;
                            }
                        }
                    }
                }
                nxt[y * width + x] = acc / cnt;
            }
        }
        std::mem::swap(&mut cur, &mut nxt);
    }
    cur
}

fn benchmark_vio_frontend() -> (usize, f64, f64, usize, usize, usize, usize, f64, f64, f64) {
    let cam = CameraIntrinsics {
        fx: 721.5377,
        fy: 721.5377,
        cx: 609.5593,
        cy: 172.8540,
        k1: -0.28,
        k2: 0.07,
        p1: 0.001,
        p2: -0.001,
        k3: -0.01,
    };
    let mut rng = Lcg(2026);
    let n_points = 100usize;
    let pts: Vec<(f64, f64)> = (0..n_points)
        .map(|_| {
            let x = rng.range(-6.0, 6.0);
            let y = rng.range(-2.2, 2.2);
            let z = rng.range(8.0, 35.0);
            (x / z, y / z)
        })
        .collect();
    let projected: Vec<(f64, f64)> = pts.iter().map(|&(xn, yn)| cam.project_distorted(xn, yn)).collect();

    let mut sse = 0.0;
    let mut max_err = 0.0_f64;
    for (&(xn_gt, yn_gt), &(u, v)) in pts.iter().zip(projected.iter()) {
        let (xn, yn) = cam.undistort_pixel(u, v, 12, 1e-9);
        let err = ((xn - xn_gt) * cam.fx).hypot((yn - yn_gt) * cam.fy);
        sse += err * err;
        if err > max_err {
            max_err = err;
        }
    }
    let rmse = (sse / n_points as f64).sqrt();

    // 40 synthetic 24x24 frames: 10 clear, 10 occluded (5 full dark, 5 quadrant), 10 blurred, 10 saturated
    let w = 24usize;
    let h = 24usize;
    let mut frames: Vec<(bool, Vec<f64>)> = Vec::with_capacity(40);
    for _ in 0..10 {
        frames.push((false, make_textured_frame(w, h, &mut rng)));
    }
    for i in 0..10 {
        let mut g = make_textured_frame(w, h, &mut rng);
        if i < 5 {
            for px in g.iter_mut() {
                if rng.next_f64() < 0.85 {
                    *px = rng.range(0.0, 12.0);
                }
            }
        } else {
            for y in 0..12 {
                for x in 0..12 {
                    g[y * w + x] = rng.range(4.0, 10.0);
                }
            }
        }
        frames.push((true, g));
    }
    for _ in 0..10 {
        let g = make_textured_frame(w, h, &mut rng);
        frames.push((true, box_blur_frame(&g, w, h, 4)));
    }
    for _ in 0..10 {
        let g: Vec<f64> = (0..(w * h))
            .map(|_| if rng.next_f64() < 0.8 { rng.range(246.0, 255.0) } else { rng.range(190.0, 240.0) })
            .collect();
        frames.push((true, g));
    }

    let mut tp = 0usize;
    let mut fp = 0usize;
    let mut fn_cnt = 0usize;
    let mut tn = 0usize;
    for &(expected, ref g) in &frames {
        let res = detect_optical_obstruction(g, w, h, 2);
        match (res.obstructed, expected) {
            (true, true) => tp += 1,
            (true, false) => fp += 1,
            (false, true) => fn_cnt += 1,
            (false, false) => tn += 1,
        }
    }

    let mut vio_lat_us: Vec<f64> = Vec::with_capacity(200);
    for iter in 0..200 {
        let t0 = Instant::now();
        let mut acc = 0.0_f64;
        for &(u, v) in &projected {
            let (xn, yn) = cam.undistort_pixel(u, v, 12, 1e-9);
            acc += xn + yn;
        }
        let obs = detect_optical_obstruction(&frames[iter % frames.len()].1, w, h, 2);
        std::hint::black_box((acc, obs.obstructed));
        vio_lat_us.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    vio_lat_us.sort_by(|a, b| a.total_cmp(b));
    let vio_p50 = vio_lat_us[vio_lat_us.len() / 2];
    let vio_p95 = vio_lat_us[(vio_lat_us.len() * 95) / 100];
    let vio_p99 = vio_lat_us[(vio_lat_us.len() * 99) / 100];

    (n_points, rmse, max_err, tp, fp, fn_cnt, tn, vio_p50, vio_p95, vio_p99)
}

fn main() {
    // Deterministic 16-target, 200-frame microbenchmark for real-time edge latency receipt
    let n_targets = 16usize;
    let n_frames = 200usize;
    let mut filters: Vec<(AxisKf, AxisKf)> = (0..n_targets)
        .map(|i| (AxisKf::new(80.0 + i as f64 * 55.0), AxisKf::new(120.0 + (i % 4) as f64 * 90.0)))
        .collect();

    let mut latencies_us: Vec<f64> = Vec::with_capacity(n_frames);
    for frame in 0..n_frames {
        let t0 = Instant::now();
        let mut pred_boxes = Vec::with_capacity(n_targets);
        for (fx, fy) in filters.iter_mut() {
            let cx = fx.predict(1.0, 1.5, 4.0);
            let cy = fy.predict(1.0, 1.5, 4.0);
            pred_boxes.push(BBox { x1: cx - 18.0, y1: cy - 14.0, x2: cx + 18.0, y2: cy + 14.0 });
        }
        let det_boxes: Vec<BBox> = (0..n_targets)
            .map(|i| {
                let cx = 80.0 + i as f64 * 55.0 + frame as f64 * 4.0;
                let cy = 120.0 + (i % 4) as f64 * 90.0 + frame as f64 * 1.5;
                BBox { x1: cx - 18.0, y1: cy - 14.0, x2: cx + 18.0, y2: cy + 14.0 }
            })
            .collect();

        let mut cost = vec![vec![1e6; n_targets]; n_targets];
        for r in 0..n_targets {
            for c in 0..n_targets {
                let iou = bbox_iou(pred_boxes[r], det_boxes[c]);
                cost[r][c] = if iou >= 0.05 { 1.0 - iou } else { 10.0 + (r as f64 - c as f64).abs() };
            }
        }
        let pairs = linear_sum_assignment(&cost);
        for (r, c) in pairs {
            let b = det_boxes[c];
            let cx = 0.5 * (b.x1 + b.x2);
            let cy = 0.5 * (b.y1 + b.y2);
            filters[r].0.update(cx, 9.0);
            filters[r].1.update(cy, 9.0);
        }
        latencies_us.push(t0.elapsed().as_secs_f64() * 1e6);
    }

    latencies_us.sort_by(|a, b| a.total_cmp(b));
    let p50 = latencies_us[n_frames / 2];
    let p95 = latencies_us[(n_frames * 95) / 100];
    let p99 = latencies_us[(n_frames * 99) / 100];
    let (v_pts, v_rmse, v_max, v_tp, v_fp, v_fn, v_tn, vp50, vp95, vp99) = benchmark_vio_frontend();
    println!(
        "{{\"engine\":\"rust-std\",\"targets\":{},\"frames\":{},\"p50_us\":{:.2},\"p95_us\":{:.2},\"p99_us\":{:.2},\"vio_frontend\":{{\"points\":{},\"undistort_rmse_px\":{:.8},\"undistort_max_err_px\":{:.8},\"obstruction_tp\":{},\"obstruction_fp\":{},\"obstruction_fn\":{},\"obstruction_tn\":{},\"vio_p50_us\":{:.2},\"vio_p95_us\":{:.2},\"vio_p99_us\":{:.2}}}}}",
        n_targets, n_frames, p50, p95, p99, v_pts, v_rmse, v_max, v_tp, v_fp, v_fn, v_tn, vp50, vp95, vp99
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hungarian_optimal_rectangular() {
        let cost = vec![vec![10.0, 2.0, 8.0], vec![1.0, 9.0, 3.0]];
        assert_eq!(linear_sum_assignment(&cost), vec![(0, 1), (1, 0)]);
    }

    #[test]
    fn kalman_tracks_linear_motion() {
        let mut fx = AxisKf::new(100.0);
        for step in 1..=10 {
            fx.predict(1.0, 1.5, 4.0);
            fx.update(100.0 + 5.0 * step as f64, 9.0);
        }
        let pred = fx.predict(1.0, 1.5, 4.0);
        assert!((pred - 155.0).abs() < 3.0);
    }

    #[test]
    fn brown_conrady_roundtrip_subpixel() {
        let cam = CameraIntrinsics {
            fx: 721.5377,
            fy: 721.5377,
            cx: 609.5593,
            cy: 172.8540,
            k1: -0.28,
            k2: 0.07,
            p1: 0.001,
            p2: -0.001,
            k3: -0.01,
        };
        let mut rng = Lcg(99);
        let mut sse = 0.0;
        let mut max_err = 0.0_f64;
        for _ in 0..50 {
            let xn = rng.range(-0.4, 0.4);
            let yn = rng.range(-0.25, 0.25);
            let (u, v) = cam.project_distorted(xn, yn);
            let (ux, uy) = cam.undistort_pixel(u, v, 12, 1e-9);
            let err = ((ux - xn) * cam.fx).hypot((uy - yn) * cam.fy);
            sse += err * err;
            if err > max_err {
                max_err = err;
            }
        }
        let rmse = (sse / 50.0).sqrt();
        assert!(rmse < 1e-5, "rmse too high: {rmse}");
        assert!(max_err < 1e-4, "max_err too high: {max_err}");
    }

    #[test]
    fn obstruction_separates_clear_and_covered() {
        let mut rng = Lcg(123);
        let clear = make_textured_frame(24, 24, &mut rng);
        assert!(!detect_optical_obstruction(&clear, 24, 24, 2).obstructed);

        let covered: Vec<f64> = (0..(24 * 24)).map(|_| rng.range(2.0, 9.0)).collect();
        assert!(detect_optical_obstruction(&covered, 24, 24, 2).obstructed);
    }
}
