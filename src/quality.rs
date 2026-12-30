//! Picture quality scores of a frame against its reference (SPEC.md section 5).

use crate::bail;
use crate::error::Result;
use crate::image::Image;
use crate::resample::Boundary;

/// Half the width of the 11x11 SSIM window.
const SSIM_HALF: i64 = 5;
const SSIM_SIGMA: f64 = 1.5;
const C1: f64 = 0.01 * 0.01;
const C2: f64 = 0.03 * 0.03;

fn check_pair(a: &Image, b: &Image, who: &str) -> Result<()> {
    a.require_same_shape(b, who)?;
    if a.transfer != b.transfer {
        bail!(
            "{who}: one picture is {:?} and the other {:?}; convert one of them first",
            a.transfer,
            b.transfer
        );
    }
    if a.data.is_empty() {
        bail!("{who}: the pictures have no pixels");
    }
    Ok(())
}

/// Peak signal-to-noise ratio in dB for a peak of 1, over all samples given; infinite for identical pictures.
pub fn psnr_db(a: &Image, b: &Image) -> Result<f64> {
    check_pair(a, b, "psnr_db")?;
    Ok(psnr_from_mse(sum_of_squares(a, b) / a.data.len() as f64))
}

/// The sum of squared differences over all samples.
pub fn squared_error(a: &Image, b: &Image) -> Result<f64> {
    check_pair(a, b, "squared_error")?;
    Ok(sum_of_squares(a, b))
}

fn sum_of_squares(a: &Image, b: &Image) -> f64 {
    a.data
        .iter()
        .zip(&b.data)
        .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
        .sum()
}

/// `-10 log10(mse)`: the ratio in dB for a peak of 1; infinite when the mean squared error is 0.
pub fn psnr_from_mse(mse: f64) -> f64 {
    if mse == 0.0 {
        return f64::INFINITY;
    }
    -10.0 * libm::log10(mse)
}

/// Structural similarity (Wang et al. 2004) of the luma, mean over every pixel of the picture.
pub fn ssim(a: &Image, b: &Image) -> Result<f64> {
    check_pair(a, b, "ssim")?;
    let (width, height) = (a.width, a.height);
    let plane = |img: &Image| -> Vec<f64> { img.luma().data.iter().map(|&v| v.into()).collect() };
    let product =
        |p: &[f64], q: &[f64]| -> Vec<f64> { p.iter().zip(q).map(|(p, q)| p * q).collect() };
    let (a, b) = (plane(a), plane(b));
    let window = window_taps();
    let smooth = |p: &[f64]| smooth(p, width, height, &window);
    let (mean_a, mean_b) = (smooth(&a), smooth(&b));
    let (mean_aa, mean_bb) = (smooth(&product(&a, &a)), smooth(&product(&b, &b)));
    let mean_ab = smooth(&product(&a, &b));
    let mut sum = 0.0;
    for i in 0..a.len() {
        let (ma, mb) = (mean_a[i], mean_b[i]);
        let var_a = mean_aa[i] - ma * ma;
        let var_b = mean_bb[i] - mb * mb;
        let cov = mean_ab[i] - ma * mb;
        sum += (2.0 * ma * mb + C1) * (2.0 * cov + C2)
            / ((ma * ma + mb * mb + C1) * (var_a + var_b + C2));
    }
    Ok(sum / a.len() as f64)
}

fn window_taps() -> Vec<f64> {
    let raw: Vec<f64> = (-SSIM_HALF..=SSIM_HALF)
        .map(|k| libm::exp(-((k * k) as f64) / (2.0 * SSIM_SIGMA * SSIM_SIGMA)))
        .collect();
    let sum: f64 = raw.iter().sum();
    raw.iter().map(|v| v / sum).collect()
}

/// Rows, then columns, in 64 bits: the window variances are small differences
/// of large means, and rounding those to 32 bits would show next to `C2`.
fn smooth(plane: &[f64], width: usize, height: usize, taps: &[f64]) -> Vec<f64> {
    let tap =
        |at: usize, n: usize, k: usize| Boundary::Reflect.map(at as i64 + k as i64 - SSIM_HALF, n);
    let mut rows = vec![0.0; plane.len()];
    let mut out = vec![0.0; plane.len()];
    for y in 0..height {
        for x in 0..width {
            for (k, w) in taps.iter().enumerate() {
                rows[y * width + x] += w * plane[y * width + tap(x, width, k)];
            }
        }
    }
    for y in 0..height {
        for (k, w) in taps.iter().enumerate() {
            let from = tap(y, height, k) * width;
            for x in 0..width {
                out[y * width + x] += w * rows[from + x];
            }
        }
    }
    out
}
