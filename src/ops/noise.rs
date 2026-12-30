//! Noise with known statistics (SPEC.md sections 3.2 to 3.6).

use super::{truth_map, Applied, OpCtx, MAX_PEAK};
use crate::bail;
use crate::error::Result;
use crate::filter::gaussian_taps;
use crate::image::{Image, Transfer};
use crate::npy::Npy;
use crate::rng::{derive_key, Site, Stream};
use serde::{Deserialize, Serialize};
use serde_json::json;

/// What a replaced sample becomes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImpulseKind {
    /// 1 or 0.
    SaltPepper,
    /// Uniform in (0, 1).
    RandomValue,
}

/// A stream and the entry the manifest keeps for it.
fn stream(ctx: &OpCtx, purpose: &str) -> (Stream, (String, String)) {
    let s = Stream::new(derive_key(ctx.seed, ctx.item_id, ctx.op_index, purpose));
    (s, (purpose.to_string(), s.key_hex()))
}

pub(super) fn gaussian(img: &Image, sigma: f64, ctx: &OpCtx) -> Applied {
    let (noise, key) = stream(ctx, "noise");
    Applied {
        image: img.map(|x, y, c, v| {
            let z = noise.normal(Site::new(x, y, ctx.frame, c), 0);
            (f64::from(v) + sigma * z) as f32
        }),
        truth: truth_map(json!({
            "sigma": sigma,
            "variance": sigma * sigma,
            "sigma_8bit": 255.0 * sigma,
            // Infinite at sigma 0, which JSON can only write as null.
            "expected_psnr_db": -20.0 * libm::log10(sigma),
        })),
        aux: Vec::new(),
        keys: vec![key],
    }
}

/// Shot noise, plus read noise when `read_sigma` is given.
pub(super) fn poisson(
    img: &Image,
    peak: f64,
    read_sigma: Option<f64>,
    who: &str,
    ctx: &OpCtx,
) -> Result<Applied> {
    img.require(Transfer::Linear, who)?;
    // Beyond 2^53 a count is no longer a whole number in a 64-bit float, and far beyond it does not fit in 64 bits.
    if let Some(v) = img.data.iter().find(|&&v| peak * f64::from(v) > MAX_PEAK) {
        bail!("{who}: the sample {v} times peak {peak} is above 2^53 events; clip the picture or lower peak");
    }
    let (shot, shot_key) = stream(ctx, "shot");
    let read = read_sigma.map(|sigma| (sigma, stream(ctx, "read")));
    let image = img.map(|x, y, c, v| {
        let site = Site::new(x, y, ctx.frame, c);
        let light = if v > 0.0 { f64::from(v) } else { 0.0 };
        let mut out = shot.poisson(peak * light, site) as f64 / peak;
        if let Some((sigma, (noise, _))) = &read {
            out += sigma * noise.normal(site, 0);
        }
        out as f32
    });
    let sigma = read_sigma.unwrap_or(0.0);
    let mut keys = vec![shot_key];
    keys.extend(read.map(|(_, (_, key))| key));
    Ok(Applied {
        image,
        truth: truth_map(json!({
            "peak": peak,
            "gain_a": 1.0 / peak,
            "offset_b": sigma * sigma,
        })),
        aux: Vec::new(),
        keys,
    })
}

pub(super) fn impulse(
    img: &Image,
    p: f64,
    kind: ImpulseKind,
    salt_fraction: f64,
    per_channel: bool,
    ctx: &OpCtx,
) -> Applied {
    let (decisions, key) = stream(ctx, "impulse");
    let mut image = img.clone();
    let mut mask = vec![0u8; img.width * img.height];
    let mut replaced = 0u64;
    // One decision covers `span` channels.
    let (sites, span) = if per_channel {
        (img.channels, 1)
    } else {
        (1, img.channels)
    };
    for y in 0..img.height {
        for x in 0..img.width {
            for s in 0..sites {
                let (u, v) = decisions.uniform_pair(Site::new(x, y, ctx.frame, s), 0);
                if u >= p {
                    continue;
                }
                let value = match kind {
                    ImpulseKind::SaltPepper if v < salt_fraction => 1.0,
                    ImpulseKind::SaltPepper => 0.0,
                    ImpulseKind::RandomValue => v as f32,
                };
                let at = img.index(x, y, s);
                image.data[at..at + span].fill(value);
                mask[y * img.width + x] = 1;
                replaced += 1;
            }
        }
    }
    let total = (img.width * img.height * sites) as f64;
    Applied {
        image,
        truth: truth_map(json!({
            "p": p,
            "replaced_count": replaced,
            "replaced_fraction": replaced as f64 / total,
        })),
        aux: vec![(
            "impulse_mask".into(),
            Npy::u8(vec![img.height, img.width], mask),
        )],
        keys: vec![key],
    }
}

pub(super) fn correlated_gaussian(
    img: &Image,
    sigma: f64,
    blur_sigma: f64,
    ctx: &OpCtx,
) -> Applied {
    let (noise, key) = stream(ctx, "noise");
    let g = gaussian_taps(blur_sigma);
    let radius = g.len() / 2;
    let g2: f64 = g.iter().map(|v| v * v).sum();

    let mut image = img.clone();
    for c in 0..img.channels {
        // A coordinate of -k is the site 2^32 - k, which is what wrapping gives.
        let site = |x: usize, y: usize| Site {
            x: (x as u32).wrapping_sub(radius as u32),
            y: (y as u32).wrapping_sub(radius as u32),
            frame: ctx.frame,
            channel: c as u8,
        };
        // Rows of the field from `radius` above the picture to `radius` below it.
        let mut rows = Vec::with_capacity(img.width * (img.height + 2 * radius));
        for y in 0..img.height + 2 * radius {
            let white: Vec<f64> = (0..img.width + 2 * radius)
                .map(|x| noise.normal(site(x, y), 0))
                .collect();
            rows.extend(white.windows(g.len()).map(|w| convolve_at(&g, w.iter())));
        }
        for y in 0..img.height {
            for x in 0..img.width {
                let column = rows[y * img.width + x..].iter().step_by(img.width);
                let f = convolve_at(&g, column.take(g.len()));
                let at = img.index(x, y, c);
                image.data[at] = (f64::from(img.data[at]) + sigma * f / g2) as f32;
            }
        }
    }

    // Two pixels share noise as long as their filter windows overlap: up to 2 * radius apart.
    let autocorrelation: Vec<f64> = (0..=2 * radius)
        .map(|d| g.iter().zip(&g[d..]).map(|(a, b)| a * b).sum::<f64>() / g2)
        .collect();
    Applied {
        image,
        truth: truth_map(json!({
            "sigma": sigma,
            "blur_sigma": blur_sigma,
            "autocorrelation": autocorrelation,
        })),
        aux: Vec::new(),
        keys: vec![key],
    }
}

/// `sum_a g[a] n(x - a)` over the samples around `x`. The Gaussian is
/// symmetric, so walking them left to right gives the same terms.
fn convolve_at<'a>(g: &[f64], samples: impl Iterator<Item = &'a f64>) -> f64 {
    g.iter().zip(samples).map(|(w, v)| w * v).sum()
}

pub(super) fn sigma_ramp(img: &Image, left: f64, right: f64, ctx: &OpCtx) -> Applied {
    let (noise, key) = stream(ctx, "noise");
    let sigma: Vec<f64> = (0..img.width)
        .map(|x| left + (right - left) * (x as f64 + 0.5) / img.width as f64)
        .collect();
    let row: Vec<f32> = sigma.iter().map(|&s| s as f32).collect();
    Applied {
        image: img.map(|x, y, c, v| {
            let z = noise.normal(Site::new(x, y, ctx.frame, c), 0);
            (f64::from(v) + sigma[x] * z) as f32
        }),
        truth: truth_map(json!({ "sigma_left": left, "sigma_right": right })),
        aux: vec![(
            "sigma_map".into(),
            Npy::f32(vec![img.height, img.width], row.repeat(img.height)),
        )],
        keys: vec![key],
    }
}
