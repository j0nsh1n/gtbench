//! Separable resampling (SPEC.md section 3.7).

use crate::image::{Image, Transfer};
use crate::kernel::Kernel;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// What a tap outside the picture reads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Boundary {
    /// The nearest edge pixel.
    Clamp,
    /// The mirror image, edge pixel repeated.
    #[default]
    Reflect,
    /// The opposite side.
    Wrap,
}

impl Boundary {
    /// Maps any index into `[0, n)`.
    pub fn map(self, j: i64, n: usize) -> usize {
        let n = n as i64;
        let inside = match self {
            Boundary::Clamp => j.clamp(0, n - 1),
            Boundary::Wrap => j.rem_euclid(n),
            Boundary::Reflect => {
                let m = j.rem_euclid(2 * n);
                if m < n {
                    m
                } else {
                    2 * n - 1 - m
                }
            }
        };
        inside as usize
    }
}

/// Input pixels per output pixel, and how far the kernel is stretched.
pub(crate) fn scale_and_stretch(n_in: usize, n_out: usize, antialias: bool) -> (f64, f64) {
    let scale = n_in as f64 / n_out as f64;
    (scale, if antialias { scale.max(1.0) } else { 1.0 })
}

/// The taps of output sample `i` before the boundary is applied, weights not normalized.
fn raw_taps(
    kernel: &Kernel,
    (scale, stretch): (f64, f64),
    phase: f64,
    i: usize,
) -> Vec<(i64, f64)> {
    let center = (i as f64 + 0.5) * scale + phase;
    let reach = kernel.radius() * stretch;
    // One index wider than needed on each side; the exact test decides.
    let first = (center - reach - 1.0).floor() as i64;
    let last = (center + reach).ceil() as i64;
    (first..=last)
        .filter_map(|j| {
            let d = j as f64 + 0.5 - center;
            (-reach <= d && d < reach).then(|| (j, kernel.eval(d / stretch)))
        })
        .collect()
}

/// For every output sample its (input index, weight) pairs, in index order;
/// the weights of one sample sum to 1.
pub fn axis_weights(
    kernel: &Kernel,
    n_in: usize,
    n_out: usize,
    antialias: bool,
    phase: f64,
    boundary: Boundary,
) -> Vec<Vec<(usize, f64)>> {
    let geometry = scale_and_stretch(n_in, n_out, antialias);
    (0..n_out)
        .map(|i| {
            let taps = raw_taps(kernel, geometry, phase, i);
            let sum: f64 = taps.iter().map(|&(_, w)| w).sum();
            let mut merged = BTreeMap::new();
            for (j, w) in taps {
                *merged.entry(boundary.map(j, n_in)).or_insert(0.0) += w / sum;
            }
            merged.into_iter().collect()
        })
        .collect()
}

/// The largest number of taps any output sample uses, counted before the
/// boundary folds taps together. Fractional scales give some samples one fewer.
pub(crate) fn max_taps(
    kernel: &Kernel,
    n_in: usize,
    n_out: usize,
    antialias: bool,
    phase: f64,
) -> usize {
    let geometry = scale_and_stretch(n_in, n_out, antialias);
    (0..n_out)
        .map(|i| raw_taps(kernel, geometry, phase, i).len())
        .max()
        .unwrap_or(0)
}

/// Filters rows with `wx`, then columns with `wy`, without rounding to 32 bits,
/// so that a caller can go on computing before the one allowed rounding.
pub(crate) fn apply_separable(
    img: &Image,
    wx: &[Vec<(usize, f64)>],
    wy: &[Vec<(usize, f64)>],
) -> Vec<f64> {
    let ch = img.channels;
    let stride = wx.len() * ch;
    let mut rows = Vec::with_capacity(stride * img.height);
    for y in 0..img.height {
        for taps in wx {
            for c in 0..ch {
                let v: f64 = taps
                    .iter()
                    .map(|&(x, w)| w * f64::from(img.get(x, y, c)))
                    .sum();
                rows.push(v);
            }
        }
    }
    let mut out = vec![0.0; stride * wy.len()];
    for (y, taps) in wy.iter().enumerate() {
        let out_row = &mut out[y * stride..(y + 1) * stride];
        for &(j, w) in taps {
            for (o, v) in out_row.iter_mut().zip(&rows[j * stride..(j + 1) * stride]) {
                *o += w * v;
            }
        }
    }
    out
}

/// A picture from 64-bit samples, rounded to 32 bits.
pub(crate) fn round_to_image(
    width: usize,
    height: usize,
    channels: usize,
    transfer: Transfer,
    samples: &[f64],
) -> Image {
    let mut img = Image::new(width, height, channels, transfer);
    for (d, &v) in img.data.iter_mut().zip(samples) {
        *d = v as f32;
    }
    img
}

/// Resizes a picture; `phase_x` and `phase_y` shift the sample positions in input pixels.
#[allow(
    clippy::too_many_arguments,
    reason = "one argument per recipe field of the resize operator"
)]
pub fn resize(
    img: &Image,
    kernel: &Kernel,
    out_width: usize,
    out_height: usize,
    antialias: bool,
    phase_x: f64,
    phase_y: f64,
    boundary: Boundary,
) -> Image {
    let wx = axis_weights(kernel, img.width, out_width, antialias, phase_x, boundary);
    let wy = axis_weights(kernel, img.height, out_height, antialias, phase_y, boundary);
    let samples = apply_separable(img, &wx, &wy);
    round_to_image(out_width, out_height, img.channels, img.transfer, &samples)
}
