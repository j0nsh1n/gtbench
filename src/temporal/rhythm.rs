//! M3: how the error of one scene point varies over a window of frames (SPEC.md section 5).

use super::warp::{sample_bilinear, Taps};
use super::ShimmerMap;
use crate::image::Image;
use crate::truth::{status, FrameTruth};
use std::f64::consts::PI;

pub(super) struct Shimmer {
    pub rms: f64,
    /// `P_0..P_{n/2}`, pooled over pixels.
    pub power: Vec<f64>,
    /// Standard deviation over the window per pixel.
    pub map: ShimmerMap,
}

/// Follows every pixel of the last frame back through `n` frames of the error
/// `d`. `None` when there are fewer frames or no point can be followed that far.
pub(super) fn shimmer(d: &[Image], truth: &[FrameTruth], n: usize) -> Option<Shimmer> {
    if d.len() < n {
        return None;
    }
    let (d, truth) = (&d[d.len() - n..], &truth[truth.len() - n..]);
    let turns: Vec<(f64, f64)> = (0..n)
        .map(|m| 2.0 * PI * m as f64 / n as f64)
        .map(|angle| (libm::cos(angle), libm::sin(angle)))
        .collect();
    let mut map = Image::new(d[0].width, d[0].height, 1, d[0].transfer);
    let mut valid = vec![0; map.data.len()];
    let mut power = vec![0.0; n / 2 + 1];
    let (mut variance_sum, mut followed) = (0.0f64, 0u64);
    for y in 0..map.height {
        for x in 0..map.width {
            let Some(series) = error_along_path(d, truth, x, y) else {
                continue;
            };
            let mean = series.iter().sum::<f64>() / n as f64;
            let variance = series.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n as f64;
            map.set(x, y, 0, variance.sqrt() as f32);
            valid[y * map.width + x] = 1;
            variance_sum += variance;
            followed += 1;
            for (j, p) in power.iter_mut().enumerate() {
                let (mut re, mut im) = (0.0, 0.0);
                for (k, v) in series.iter().enumerate() {
                    let (cos, sin) = turns[j * k % n];
                    re += v * cos;
                    im -= v * sin;
                }
                *p += (re * re + im * im) / (n * n) as f64;
            }
        }
    }
    if followed == 0 {
        return None;
    }
    for p in &mut power {
        *p /= followed as f64;
    }
    Some(Shimmer {
        rms: (variance_sum / followed as f64).sqrt(),
        power,
        map: ShimmerMap { map, valid },
    })
}

/// The errors `D_0, D_1, ...` met by the point seen at pixel `(x, y)` of the
/// last frame, newest first. The position carries the composed flow of the spec.
fn error_along_path(d: &[Image], truth: &[FrameTruth], x: usize, y: usize) -> Option<Vec<f64>> {
    let (width, height) = (d[0].width, d[0].height);
    let (mut px, mut py) = (x as f64 + 0.5, y as f64 + 0.5);
    let last = d.len() - 1;
    let mut series = vec![f64::from(d[last].get(x, y, 0))];
    for newer in (1..=last).rev() {
        // Pixel (i, j) covers [i, i+1) x [j, j+1), so the floor is the nearest pixel.
        let nearest = py as usize * width + px as usize;
        if truth[newer].status[nearest] != status::VALID {
            return None;
        }
        let taps = Taps::at(width, height, px, py)?;
        px += taps.blend(&truth[newer].flow.data, 2, 0);
        py += taps.blend(&truth[newer].flow.data, 2, 1);
        series.push(sample_bilinear(&d[newer - 1], px, py)?);
    }
    Some(series)
}
