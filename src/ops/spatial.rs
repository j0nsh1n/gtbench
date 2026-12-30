//! Resizing and filtering as recorded steps (SPEC.md sections 3.7 and 3.10).

use super::{truth_map, Applied};
use crate::filter::{convolve_exact, gaussian_taps, step_extremes, unsharp_taps};
use crate::image::Image;
use crate::kernel::Kernel;
use crate::resample::{self, max_taps, round_to_image, scale_and_stretch, Boundary};
use serde_json::json;

pub(super) fn resize(
    img: &Image,
    kernel: &Kernel,
    (out_width, out_height): (usize, usize),
    antialias: bool,
    (phase_x, phase_y): (f64, f64),
    boundary: Boundary,
) -> Applied {
    let (scale_x, stretch_x) = scale_and_stretch(img.width, out_width, antialias);
    let (scale_y, stretch_y) = scale_and_stretch(img.height, out_height, antialias);
    let truth = truth_map(json!({
        "scale_x": scale_x,
        "scale_y": scale_y,
        "stretch_x": stretch_x,
        "stretch_y": stretch_y,
        "taps_x": max_taps(kernel, img.width, out_width, antialias, phase_x),
        "taps_y": max_taps(kernel, img.height, out_height, antialias, phase_y),
    }));
    let image = resample::resize(
        img, kernel, out_width, out_height, antialias, phase_x, phase_y, boundary,
    );
    Applied::new(image, truth)
}

/// Convolution with `taps`, recorded with its step response.
pub(super) fn filter(img: &Image, taps: &[f64]) -> Applied {
    let samples = convolve_exact(img, taps, Boundary::Reflect);
    filtered(img, &samples, taps)
}

pub(super) fn unsharp(img: &Image, sigma: f64, amount: f64) -> Applied {
    let mut samples = convolve_exact(img, &gaussian_taps(sigma), Boundary::Reflect);
    for (s, &x) in samples.iter_mut().zip(&img.data) {
        let x = f64::from(x);
        *s = x + amount * (x - *s);
    }
    filtered(img, &samples, &unsharp_taps(sigma, amount))
}

fn filtered(img: &Image, samples: &[f64], taps: &[f64]) -> Applied {
    let (overshoot, undershoot) = step_extremes(taps);
    Applied::new(
        round_to_image(img.width, img.height, img.channels, img.transfer, samples),
        truth_map(json!({
            "taps": taps,
            "step_overshoot": overshoot,
            "step_undershoot": undershoot,
        })),
    )
}
