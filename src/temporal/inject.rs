//! Known faults for testing the checker (SPEC.md section 6).

use super::{check_frames, warp};
use crate::bail;
use crate::error::Result;
use crate::filter::{convolve_separable, gaussian_taps, MAX_BLUR_SIGMA, MIN_BLUR_SIGMA};
use crate::image::Image;
use crate::kernel::no_fields;
use crate::resample::Boundary;
use crate::rng::{derive_key, Site, Stream};
use crate::truth::FrameTruth;
use serde::{Deserialize, Serialize};

/// One fault of known size.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Injector {
    /// No fault: the reference itself.
    #[serde(deserialize_with = "no_fields")]
    Ideal,
    /// The same Gaussian blur on every frame.
    Blur { sigma: f64 },
    /// Brightness that alternates between `1 + amplitude` and `1 - amplitude`.
    Flicker { amplitude: f64 },
    /// Fresh noise on every frame.
    Shimmer { sigma: f64 },
    /// A share `alpha` of the last output kept at the same screen position.
    Ghost { alpha: f64 },
    /// A share `alpha` of the last output kept along the motion, also where that history is wrong.
    StaleHistory { alpha: f64 },
    /// Noise on fresh pixels that fades by `decay` per frame of age.
    FreshPixelNoise { sigma: f64, decay: f64 },
}

impl Injector {
    fn validate(&self) -> Result<()> {
        let (ok, rule) = match *self {
            Injector::Ideal => (true, ""),
            Injector::Blur { sigma } => (
                (MIN_BLUR_SIGMA..=MAX_BLUR_SIGMA).contains(&sigma),
                "sigma must be between 0.001 and 256",
            ),
            Injector::Flicker { amplitude } => (amplitude.is_finite(), "amplitude must be finite"),
            Injector::Shimmer { sigma } => (
                sigma.is_finite() && sigma >= 0.0,
                "sigma must be finite and not negative",
            ),
            Injector::Ghost { alpha } | Injector::StaleHistory { alpha } => (
                (0.0..=1.0).contains(&alpha),
                "alpha must be between 0 and 1",
            ),
            Injector::FreshPixelNoise { sigma, decay } => (
                sigma.is_finite() && sigma >= 0.0 && (0.0..=1.0).contains(&decay),
                "sigma must be finite and not negative, decay between 0 and 1",
            ),
        };
        if !ok {
            bail!("{self:?}: {rule}");
        }
        Ok(())
    }
}

/// The reference frames with the fault added. The same seed gives the same bits.
pub fn inject(
    injector: &Injector,
    reference: &[Image],
    truth: &[FrameTruth],
    seed: u64,
) -> Result<Vec<Image>> {
    injector.validate()?;
    check_frames("reference", reference, truth)?;
    let stream = |purpose: &str| Stream::new(derive_key(seed, "inject", 0, purpose));
    Ok(match *injector {
        Injector::Ideal => reference.to_vec(),
        Injector::Blur { sigma } => {
            let taps = gaussian_taps(sigma);
            reference
                .iter()
                .map(|r| convolve_separable(r, &taps, Boundary::Reflect))
                .collect()
        }
        Injector::Flicker { amplitude } => per_sample(reference, |t, _, _, _, r| {
            r * (1.0 + if t % 2 == 0 { amplitude } else { -amplitude })
        }),
        Injector::Shimmer { sigma } => {
            let noise = stream("shimmer");
            per_sample(reference, |t, x, y, c, r| {
                r + sigma * noise.normal(Site::new(x, y, t as u32, c), 0)
            })
        }
        Injector::FreshPixelNoise { sigma, decay } => {
            let noise = stream("fresh");
            per_sample(reference, |t, x, y, c, r| {
                let age = truth[t].age[y * truth[t].width() + x];
                let strength = sigma * libm::pow(decay, f64::from(age));
                r + strength * noise.normal(Site::new(x, y, t as u32, c), 0)
            })
        }
        Injector::Ghost { alpha } => accumulate(reference, |last, _, x, y, c, r| {
            (1.0 - alpha) * r + alpha * f64::from(last.get(x, y, c))
        }),
        Injector::StaleHistory { alpha } => accumulate(reference, |last, t, x, y, c, r| {
            match warp::follow(&truth[t].flow, x, y) {
                Some(taps) => (1.0 - alpha) * r + alpha * taps.blend(&last.data, last.channels, c),
                None => r,
            }
        }),
    })
}

/// Every sample mapped by `f(frame, x, y, channel, reference value)`.
fn per_sample(
    reference: &[Image],
    f: impl Fn(usize, usize, usize, usize, f64) -> f64,
) -> Vec<Image> {
    reference
        .iter()
        .enumerate()
        .map(|(t, r)| r.map(|x, y, c, v| f(t, x, y, c, f64::from(v)) as f32))
        .collect()
}

/// Frame 0 is the reference; every later sample is `f(last output, frame, x, y, channel, reference value)`.
fn accumulate(
    reference: &[Image],
    f: impl Fn(&Image, usize, usize, usize, usize, f64) -> f64,
) -> Vec<Image> {
    let mut out: Vec<Image> = Vec::with_capacity(reference.len());
    for (t, r) in reference.iter().enumerate() {
        let next = match out.last() {
            None => r.clone(),
            Some(last) => r.map(|x, y, c, v| f(last, t, x, y, c, f64::from(v)) as f32),
        };
        out.push(next);
    }
    out
}
