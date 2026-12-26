//! Zero-dependency Rust real-time core: 2D Constant-Velocity Kalman + exact O(n^3) Hungarian matcher.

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
    println!(
        "{{\"engine\":\"rust-std\",\"targets\":{},\"frames\":{},\"p50_us\":{:.2},\"p95_us\":{:.2},\"p99_us\":{:.2}}}",
        n_targets, n_frames, p50, p95, p99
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
}
