//! The temporal stability checker (SPEC.md section 5): scores a sequence of
//! frames with known motion for flicker, shimmer, ghosting and slow recovery.

mod ghost;
pub mod inject;
mod rhythm;
pub mod warp;

pub use inject::{inject, Injector};
pub use warp::{sample_bilinear, warp, Warped};

use crate::bail;
use crate::error::Result;
use crate::image::Image;
use crate::quality;
use crate::truth::{status, FrameTruth};
use serde::{Deserialize, Serialize};

/// The version of the rules that turn frames into scores. It changes with every
/// change that can alter a figure, because scores of two versions cannot be compared.
pub const SCORING_VERSION: &str = "gtbench.scoring/1";

/// The frames to score and what is known about them.
pub struct Sequence<'a> {
    /// Frames under test, with any channel count; luma is taken inside.
    pub output: &'a [Image],
    /// What the frames should have been; same count, shape and transfer.
    pub reference: Option<&'a [Image]>,
    /// One per frame; entry 0 has status 3 everywhere.
    pub truth: &'a [FrameTruth],
}

/// Settings of the checker.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct TemporalOptions {
    /// Frames in the shimmer window (M3); match it to the jitter period.
    pub window: usize,
    /// Number of older frames in the ghost fit (M4).
    pub ghost_lags: usize,
    /// Smallest change since the previous frame for a pixel to enter the ghost fit.
    pub ghost_tau: f64,
    /// Pixels older than this many frames count as settled (M5).
    pub max_age: usize,
}

impl Default for TemporalOptions {
    fn default() -> Self {
        TemporalOptions {
            window: 8,
            ghost_lags: 4,
            ghost_tau: 0.02,
            max_age: 16,
        }
    }
}

/// Reads a figure that may be `null` but must be there: a figure that got lost
/// on the way must not read as one that is undefined.
fn present<'de, D, T>(from: D) -> std::result::Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::deserialize(from)
}

/// The scores of one sequence. A figure is `None` when its inputs are missing or it is undefined.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct TemporalReport {
    pub frames: usize,
    /// Pixels with usable history, over all frames after the first.
    pub valid_pixels: u64,
    /// Pixels that were hidden a frame earlier (status 1), over all frames; the age figures rest on them.
    pub uncovered_pixels: u64,
    /// M1: change of the output along the motion.
    pub warp_rms: f64,
    /// Mean sum of squared bilinear weights over the valid pixels.
    pub blend_q: f64,
    /// Error against the reference over the valid pixels.
    #[serde(deserialize_with = "present")]
    pub error_rms: Option<f64>,
    /// M2: change of the error along the motion.
    #[serde(deserialize_with = "present")]
    pub residual_rms: Option<f64>,
    /// M2: 1 for an error that travels with the content, 0 for one that is new every frame.
    #[serde(deserialize_with = "present")]
    pub persistence: Option<f64>,
    /// M3: spread of the error along the motion within the window.
    #[serde(deserialize_with = "present")]
    pub shimmer_rms: Option<f64>,
    /// M3: error power at 0, 1, ... `window / 2` cycles per window.
    pub rhythm: Vec<f64>,
    /// M4: share of each older frame, newest first, at the same screen position.
    pub ghost_weights: Vec<f64>,
    /// M4: sum of `ghost_weights`.
    #[serde(deserialize_with = "present")]
    pub ghost_weight: Option<f64>,
    /// M4: how far the older frames are from being mixes of each other, 0 to 1; near 0 the
    /// weights mean nothing. Depends on the reference and the settings, never on the output.
    #[serde(deserialize_with = "present")]
    pub ghost_separation: Option<f64>,
    /// M5: error at age 0, 1, ... `max_age` of pixels that appeared after the first frame.
    pub age_curve: Vec<Option<f64>>,
    /// M5: error of pixels older than `max_age`.
    #[serde(deserialize_with = "present")]
    pub steady_error: Option<f64>,
    /// M5: error at age 0 over `steady_error`; undefined when that is 0.
    #[serde(deserialize_with = "present")]
    pub fresh_penalty: Option<f64>,
    /// M5: smallest age whose error is within 10 % of `steady_error`.
    #[serde(deserialize_with = "present")]
    pub frames_to_recover: Option<usize>,
    /// M6: change of the mean brightness error from frame to frame.
    #[serde(deserialize_with = "present")]
    pub flicker_rms: Option<f64>,
    /// From the squared luma error of all frames together; infinite when every
    /// frame equals its reference, which JSON writes as null.
    #[serde(deserialize_with = "present")]
    pub psnr_db: Option<f64>,
    /// Of the luma, mean over all frames.
    #[serde(deserialize_with = "present")]
    pub ssim: Option<f64>,
}

/// One-channel pictures behind the scores; all empty without a reference.
pub struct TemporalMaps {
    /// Output minus reference, one per frame.
    pub error: Vec<Image>,
    /// Change of the error along the motion, one per frame; 0 at pixels without usable history.
    pub residual: Vec<Image>,
    /// 1 at the pixels with usable history, one per frame; all 0 in frame 0.
    pub valid: Vec<Vec<u8>>,
    /// Absent when the report has no `shimmer_rms`.
    pub shimmer: Option<ShimmerMap>,
}

/// The shimmer map with the mask that says which of its zeros are figures.
pub struct ShimmerMap {
    /// Spread of the error over the window; 0 where `valid` is 0.
    pub map: Image,
    /// 1 at the pixels that could be followed through the window.
    pub valid: Vec<u8>,
}

/// Scores a sequence with every metric of SPEC.md section 5.
pub fn evaluate(seq: &Sequence, opt: &TemporalOptions) -> Result<(TemporalReport, TemporalMaps)> {
    opt.validate()?;
    check_sequence(seq)?;
    let output = lumas(seq.output);
    let steps = output_steps(&output, seq.truth)?;
    let mut report = TemporalReport {
        frames: output.len(),
        valid_pixels: steps.valid_pixels,
        uncovered_pixels: seq
            .truth
            .iter()
            .flat_map(|t| &t.status)
            .filter(|&&s| s == status::DISOCCLUDED)
            .count() as u64,
        warp_rms: steps.warp_rms,
        blend_q: steps.blend_q,
        error_rms: None,
        residual_rms: None,
        persistence: None,
        shimmer_rms: None,
        rhythm: Vec::new(),
        ghost_weights: Vec::new(),
        ghost_weight: None,
        ghost_separation: None,
        age_curve: Vec::new(),
        steady_error: None,
        fresh_penalty: None,
        frames_to_recover: None,
        flicker_rms: None,
        psnr_db: None,
        ssim: None,
    };
    let mut maps = TemporalMaps {
        error: Vec::new(),
        residual: Vec::new(),
        valid: Vec::new(),
        shimmer: None,
    };
    let Some(reference) = seq.reference else {
        return Ok((report, maps));
    };
    let reference = lumas(reference);
    maps.error = output
        .iter()
        .zip(&reference)
        .map(|(o, r)| o.map(|x, y, c, v| v - r.get(x, y, c)))
        .collect();

    let steps = error_steps(&maps.error, seq.truth);
    report.error_rms = Some(steps.error_rms);
    report.residual_rms = Some(steps.residual_rms);
    report.persistence = steps.persistence;
    maps.residual = steps.maps;
    maps.valid = steps.valid;

    if let Some(shimmer) = rhythm::shimmer(&maps.error, seq.truth, opt.window) {
        report.shimmer_rms = Some(shimmer.rms);
        report.rhythm = shimmer.power;
        maps.shimmer = Some(shimmer.map);
    }
    let (fit, separation) = ghost::weights(&maps.error, &reference, opt.ghost_lags, opt.ghost_tau);
    report.ghost_separation = Some(separation);
    if let Some(h) = fit {
        report.ghost_weight = Some(h.iter().sum());
        report.ghost_weights = h;
    }

    let (curve, steady) = error_by_age(&maps.error, seq.truth, opt.max_age);
    report.fresh_penalty = match (curve[0], steady) {
        (Some(fresh), Some(steady)) if steady > 0.0 => Some(fresh / steady),
        _ => None,
    };
    report.frames_to_recover = steady.and_then(|steady| {
        curve
            .iter()
            .position(|e| e.is_some_and(|e| e <= 1.1 * steady))
    });
    report.age_curve = curve;
    report.steady_error = steady;

    report.flicker_rms = Some(flicker(&output, &reference));
    // The squared error is pooled before the logarithm: a mean of per-frame
    // values would be infinite as soon as one frame equals its reference.
    let (mut squared, mut samples, mut ssim_sum) = (0.0, 0usize, 0.0);
    for (o, r) in output.iter().zip(&reference) {
        squared += quality::squared_error(o, r)?;
        samples += o.data.len();
        ssim_sum += quality::ssim(o, r)?;
    }
    report.psnr_db = Some(quality::psnr_from_mse(squared / samples as f64));
    report.ssim = Some(ssim_sum / output.len() as f64);
    Ok((report, maps))
}

fn lumas(frames: &[Image]) -> Vec<Image> {
    frames.iter().map(Image::luma).collect()
}

impl TemporalOptions {
    /// Fails on settings the measures cannot work with.
    pub fn validate(&self) -> Result<()> {
        if self.window < 2 {
            bail!("window must be at least 2 frames, got {}", self.window);
        }
        if self.ghost_lags == 0 {
            bail!("ghost_lags must be at least 1");
        }
        if !(self.ghost_tau.is_finite() && self.ghost_tau >= 0.0) {
            bail!(
                "ghost_tau must be finite and not negative, got {}",
                self.ghost_tau
            );
        }
        // Ages are stored capped at 255, so nothing could be older than that.
        if self.max_age > 254 {
            bail!("max_age must be at most 254, got {}", self.max_age);
        }
        Ok(())
    }
}

fn check_sequence(seq: &Sequence) -> Result<()> {
    check_frames("output", seq.output, seq.truth)?;
    if seq.output.len() < 2 {
        bail!("a temporal check needs at least 2 frames, got 1");
    }
    if let Some(reference) = seq.reference {
        check_frames("reference", reference, seq.truth)?;
        seq.output[0].require_same_shape(&reference[0], "output against reference")?;
        if seq.output[0].transfer != reference[0].transfer {
            bail!(
                "output is {:?} but reference is {:?}; convert one of them first",
                seq.output[0].transfer,
                reference[0].transfer
            );
        }
    }
    Ok(())
}

/// Fails unless there is one truth per frame, all of one size, and every sample is a number.
fn check_frames(who: &str, frames: &[Image], truth: &[FrameTruth]) -> Result<()> {
    if frames.len() != truth.len() {
        bail!(
            "{who}: {} frames but ground truth for {}",
            frames.len(),
            truth.len()
        );
    }
    let Some(first) = frames.first() else {
        bail!("{who}: no frames");
    };
    let pixels = first.width * first.height;
    if pixels == 0 {
        bail!("{who}: the frames have no pixels");
    }
    for (t, (frame, truth)) in frames.iter().zip(truth).enumerate() {
        first.require_same_shape(frame, &format!("{who} frame {t}"))?;
        if frame.transfer != first.transfer {
            bail!("{who} frame {t}: transfer differs from frame 0");
        }
        if (truth.width(), truth.height()) != (first.width, first.height)
            || truth.status.len() != pixels
            || truth.age.len() != pixels
        {
            bail!("{who} frame {t}: the ground truth has another size");
        }
        // A NaN would make every score NaN, and a NaN passes no threshold and fails none.
        if let Some(i) = frame.data.iter().position(|v| !v.is_finite()) {
            bail!("{who} frame {t}: sample {i} is {}", frame.data[i]);
        }
    }
    Ok(())
}

/// Calls `f(pixel, warped previous value, sum of squared weights)` for every
/// pixel of a frame whose history is valid and whose sample position is inside the picture.
fn for_each_valid(previous: &Image, truth: &FrameTruth, mut f: impl FnMut(usize, f64, f64)) {
    let warped = warp(previous, &truth.flow);
    for (i, &s) in truth.status.iter().enumerate() {
        if s == status::VALID && warped.valid[i] {
            f(
                i,
                f64::from(warped.image.data[i]),
                f64::from(warped.weight_sq[i]),
            );
        }
    }
}

struct OutputSteps {
    valid_pixels: u64,
    warp_rms: f64,
    blend_q: f64,
}

/// M1, over the frames after the first.
fn output_steps(output: &[Image], truth: &[FrameTruth]) -> Result<OutputSteps> {
    let (mut n, mut sum_sq, mut sum_q) = (0u64, 0.0f64, 0.0f64);
    for t in 1..output.len() {
        for_each_valid(&output[t - 1], &truth[t], |i, before, q| {
            sum_sq += (f64::from(output[t].data[i]) - before).powi(2);
            sum_q += q;
            n += 1;
        });
    }
    if n == 0 {
        bail!("no pixel of any frame has a usable history, so nothing can be compared");
    }
    Ok(OutputSteps {
        valid_pixels: n,
        warp_rms: (sum_sq / n as f64).sqrt(),
        blend_q: sum_q / n as f64,
    })
}

struct ErrorSteps {
    error_rms: f64,
    residual_rms: f64,
    persistence: Option<f64>,
    maps: Vec<Image>,
    valid: Vec<Vec<u8>>,
}

/// M2 on the error frames `d`; [`output_steps`] has made sure that there are valid pixels.
fn error_steps(d: &[Image], truth: &[FrameTruth]) -> ErrorSteps {
    let blank = Image::new(d[0].width, d[0].height, 1, d[0].transfer);
    let mut maps = vec![blank; d.len()];
    let mut valid = vec![vec![0; d[0].data.len()]; d.len()];
    let (mut n, mut now_sq, mut before_sq, mut product, mut residual_sq) =
        (0u64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for t in 1..d.len() {
        for_each_valid(&d[t - 1], &truth[t], |i, before, _| {
            let now = f64::from(d[t].data[i]);
            let residual = now - before;
            maps[t].data[i] = residual as f32;
            valid[t][i] = 1;
            now_sq += now * now;
            before_sq += before * before;
            product += now * before;
            residual_sq += residual * residual;
            n += 1;
        });
    }
    ErrorSteps {
        error_rms: (now_sq / n as f64).sqrt(),
        residual_rms: (residual_sq / n as f64).sqrt(),
        persistence: (now_sq > 0.0 && before_sq > 0.0)
            .then(|| product / (now_sq.sqrt() * before_sq.sqrt())),
        maps,
        valid,
    }
}

/// M5: the error at each age up to `max_age` of pixels that appeared after the first frame,
/// and the error of all older pixels.
fn error_by_age(
    d: &[Image],
    truth: &[FrameTruth],
    max_age: usize,
) -> (Vec<Option<f64>>, Option<f64>) {
    // The last entry collects everything older than max_age.
    let mut sums = vec![(0.0f64, 0u64); max_age + 2];
    for (t, (d, truth)) in d.iter().zip(truth).enumerate() {
        for (&error, &age) in d.data.iter().zip(&truth.age) {
            let age = usize::from(age);
            // Age t means visible since the first frame: the start of the sequence, not a recovery.
            if age < t || age > max_age {
                let (sum, n) = &mut sums[age.min(max_age + 1)];
                *sum += f64::from(error).powi(2);
                *n += 1;
            }
        }
    }
    let mut curve: Vec<Option<f64>> = sums
        .into_iter()
        .map(|(sum, n)| (n > 0).then(|| (sum / n as f64).sqrt()))
        .collect();
    let steady = curve.pop().flatten();
    (curve, steady)
}

/// M6 over all pixels of the frames after the first.
fn flicker(output: &[Image], reference: &[Image]) -> f64 {
    let mean =
        |img: &Image| img.data.iter().map(|&v| f64::from(v)).sum::<f64>() / img.data.len() as f64;
    let g: Vec<f64> = output
        .iter()
        .zip(reference)
        .map(|(o, r)| mean(o) - mean(r))
        .collect();
    let sum_sq: f64 = g.windows(2).map(|w| (w[1] - w[0]).powi(2)).sum();
    (sum_sq / (g.len() - 1) as f64).sqrt()
}
