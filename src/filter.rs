//! Separable filters of fixed size (SPEC.md section 3.10).

use crate::image::Image;
use crate::kernel::sinc;
use crate::resample::{apply_separable, round_to_image, Boundary};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// The blur widths the Gaussian taps are made for. Below the first the taps
/// are the identity to 32 bits, and far below it `2 sigma^2` underflows to 0.
/// Above the second they need more than 1024 taps a side.
pub const MIN_BLUR_SIGMA: f64 = 0.001;
pub const MAX_BLUR_SIGMA: f64 = 256.0;

/// How the taps of a truncated sinc fade out.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Window {
    Rect,
    Hann,
    Lanczos,
}

impl Window {
    fn weight(self, k: f64, half_taps: f64) -> f64 {
        match self {
            Window::Rect => 1.0,
            Window::Hann => 0.5 + 0.5 * libm::cos(PI * k / (half_taps + 1.0)),
            Window::Lanczos => sinc(k / (half_taps + 1.0)),
        }
    }
}

/// `f(k)` for `k = -half..=half`, divided by the sum.
fn normalized(half: usize, f: impl Fn(f64) -> f64) -> Vec<f64> {
    let half = half as i64;
    let raw: Vec<f64> = (-half..=half).map(|k| f(k as f64)).collect();
    let sum: f64 = raw.iter().sum();
    raw.into_iter().map(|v| v / sum).collect()
}

/// Gaussian taps for `k = -R..=R`, `R = ceil(4 sigma)`, summing to 1. `sigma` must be above 0.
pub fn gaussian_taps(sigma: f64) -> Vec<f64> {
    normalized((4.0 * sigma).ceil() as usize, |k| {
        libm::exp(-k * k / (2.0 * sigma * sigma))
    })
}

/// Low-pass taps with `cutoff` in cycles per pixel, summing to 1.
pub fn sinc_lowpass_taps(cutoff: f64, half_taps: usize, window: Window) -> Vec<f64> {
    normalized(half_taps, |k| {
        2.0 * cutoff * sinc(2.0 * cutoff * k) * window.weight(k, half_taps as f64)
    })
}

/// The 1-D taps of unsharp masking: `(1 + amount) delta - amount g`.
pub fn unsharp_taps(sigma: f64, amount: f64) -> Vec<f64> {
    let mut taps: Vec<f64> = gaussian_taps(sigma).iter().map(|g| -amount * g).collect();
    let center = taps.len() / 2;
    taps[center] += 1.0 + amount;
    taps
}

/// [`convolve_separable`] before the rounding to 32 bits.
pub(crate) fn convolve_exact(img: &Image, taps: &[f64], boundary: Boundary) -> Vec<f64> {
    assert!(taps.len() % 2 == 1, "need an odd number of taps");
    let half = (taps.len() / 2) as i64;
    let axis = |n: usize| -> Vec<Vec<(usize, f64)>> {
        (0..n as i64)
            .map(|x| {
                (-half..=half)
                    .zip(taps)
                    .map(|(k, &w)| (boundary.map(x - k, n), w))
                    .collect()
            })
            .collect()
    };
    apply_separable(img, &axis(img.width), &axis(img.height))
}

/// Convolves rows, then columns, with an odd number of taps centred on the pixel.
pub fn convolve_separable(img: &Image, taps: &[f64], boundary: Boundary) -> Image {
    let samples = convolve_exact(img, taps, boundary);
    round_to_image(img.width, img.height, img.channels, img.transfer, &samples)
}

/// How far the response to a unit step goes above 1 and below 0: (overshoot, undershoot).
pub fn step_extremes(taps: &[f64]) -> (f64, f64) {
    let (mut level, mut lo, mut hi) = (0.0, 0.0f64, 1.0f64);
    for t in taps {
        level += t;
        lo = lo.min(level);
        hi = hi.max(level);
    }
    (hi - 1.0, 0.0 - lo)
}
