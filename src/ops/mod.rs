//! The degradation operators and the pipeline that records them (SPEC.md section 3).

mod jpeg;
mod noise;
mod quantize;
mod spatial;
mod video;

pub use jpeg::Chroma;
pub use noise::ImpulseKind;
pub use video::{Matrix, Range, Siting, Subsampling};

use crate::bail;
use crate::error::{Error, Result};
use crate::filter::{gaussian_taps, sinc_lowpass_taps, Window, MAX_BLUR_SIGMA, MIN_BLUR_SIGMA};
use crate::image::{Image, Transfer, MAX_SIDE};
use crate::kernel::{no_fields, Kernel};
use crate::npy::Npy;
use crate::resample::Boundary;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;

/// Where a step runs; together with a purpose it selects the random stream.
#[derive(Clone, Copy, Debug)]
pub struct OpCtx<'a> {
    pub seed: u64,
    pub item_id: &'a str,
    pub op_index: u32,
    pub frame: u32,
}

/// The result of one operator.
#[derive(Clone, Debug)]
pub struct Applied {
    pub image: Image,
    /// Exact values an analyzer can be checked against.
    pub truth: Map<String, Value>,
    /// Per-pixel truth, by its name in the spec.
    pub aux: Vec<(String, Npy)>,
    /// (purpose, key in hex) of every random stream used.
    pub keys: Vec<(String, String)>,
}

impl Applied {
    fn new(image: Image, truth: Map<String, Value>) -> Self {
        Applied {
            image,
            truth,
            aux: Vec::new(),
            keys: Vec::new(),
        }
    }
}

/// One degradation step with its parameters, as a recipe spells it.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Op {
    #[serde(deserialize_with = "no_fields")]
    ToLinear,
    #[serde(deserialize_with = "no_fields")]
    ToSrgb,
    Clip {
        lo: f64,
        hi: f64,
    },
    GaussianNoise {
        sigma: f64,
    },
    PoissonNoise {
        peak: f64,
    },
    PoissonGaussianNoise {
        peak: f64,
        read_sigma: f64,
    },
    ImpulseNoise {
        p: f64,
        kind: ImpulseKind,
        #[serde(default = "one_half")]
        salt_fraction: f64,
        #[serde(default)]
        per_channel: bool,
    },
    CorrelatedGaussianNoise {
        sigma: f64,
        blur_sigma: f64,
    },
    SigmaRampNoise {
        sigma_left: f64,
        sigma_right: f64,
    },
    Resize {
        kernel: Kernel,
        out_width: usize,
        out_height: usize,
        #[serde(default = "yes")]
        antialias: bool,
        #[serde(default)]
        phase_x: f64,
        #[serde(default)]
        phase_y: f64,
        #[serde(default)]
        boundary: Boundary,
    },
    JpegLike {
        quality: u8,
        #[serde(default)]
        chroma: Chroma,
        #[serde(default)]
        grid_x: u8,
        #[serde(default)]
        grid_y: u8,
    },
    Quantize {
        bits: u8,
    },
    Video {
        matrix: Matrix,
        range: Range,
        bits: u8,
        chroma: Subsampling,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        siting: Option<Siting>,
    },
    GaussianBlur {
        sigma: f64,
    },
    Unsharp {
        sigma: f64,
        amount: f64,
    },
    SincLowpass {
        cutoff: f64,
        half_taps: usize,
        window: Window,
    },
}

fn one_half() -> f64 {
    0.5
}

fn yes() -> bool {
    true
}

/// Counts above this are not all representable in a 64-bit float.
const MAX_PEAK: f64 = 9_007_199_254_740_992.0;

/// Sample positions beyond this many pixels lose the fraction that matters.
const MAX_PHASE: f64 = 2_147_483_648.0;

/// The longest low-pass filter: 8193 taps.
const MAX_HALF_TAPS: usize = 4096;

impl Op {
    /// The operator's name in recipes and manifests.
    pub fn name(&self) -> &'static str {
        match self {
            Op::ToLinear => "to_linear",
            Op::ToSrgb => "to_srgb",
            Op::Clip { .. } => "clip",
            Op::GaussianNoise { .. } => "gaussian_noise",
            Op::PoissonNoise { .. } => "poisson_noise",
            Op::PoissonGaussianNoise { .. } => "poisson_gaussian_noise",
            Op::ImpulseNoise { .. } => "impulse_noise",
            Op::CorrelatedGaussianNoise { .. } => "correlated_gaussian_noise",
            Op::SigmaRampNoise { .. } => "sigma_ramp_noise",
            Op::Resize { .. } => "resize",
            Op::JpegLike { .. } => "jpeg_like",
            Op::Quantize { .. } => "quantize",
            Op::Video { .. } => "video",
            Op::GaussianBlur { .. } => "gaussian_blur",
            Op::Unsharp { .. } => "unsharp",
            Op::SincLowpass { .. } => "sinc_lowpass",
        }
    }

    /// Fails, naming the field, when a parameter is outside its range.
    pub fn validate(&self) -> Result<()> {
        let who = self.name();
        let check = |ok: bool, field: &str, rule: &str, got: f64| {
            if ok {
                Ok(())
            } else {
                Err(Error(format!("{who}: {field} must be {rule}, got {got}")))
            }
        };
        let finite = |field: &str, v: f64| check(v.is_finite(), field, "a finite number", v);
        let not_negative = |field: &str, v: f64| {
            check(
                v.is_finite() && v >= 0.0,
                field,
                "finite and not negative",
                v,
            )
        };
        let share =
            |field: &str, v: f64| check((0.0..=1.0).contains(&v), field, "between 0 and 1", v);
        let blur_width = |field: &str, v: f64| {
            check(
                (MIN_BLUR_SIGMA..=MAX_BLUR_SIGMA).contains(&v),
                field,
                "between 0.001 and 256",
                v,
            )
        };
        let whole = |field: &str, v: usize, lo: usize, hi: usize| {
            let rule = format!("between {lo} and {hi}");
            check((lo..=hi).contains(&v), field, &rule, v as f64)
        };
        let peak_range = |v: f64| {
            check(
                v > 0.0 && v <= MAX_PEAK,
                "peak",
                "above 0 and at most 2^53",
                v,
            )
        };
        match *self {
            Op::ToLinear | Op::ToSrgb => Ok(()),
            Op::Clip { lo, hi } => {
                finite("lo", lo)?;
                finite("hi", hi)?;
                check(lo <= hi, "lo", &format!("at most hi ({hi})"), lo)
            }
            Op::GaussianNoise { sigma } => not_negative("sigma", sigma),
            Op::PoissonNoise { peak } => peak_range(peak),
            Op::PoissonGaussianNoise { peak, read_sigma } => {
                peak_range(peak)?;
                not_negative("read_sigma", read_sigma)
            }
            Op::ImpulseNoise {
                p, salt_fraction, ..
            } => {
                share("p", p)?;
                share("salt_fraction", salt_fraction)
            }
            Op::CorrelatedGaussianNoise { sigma, blur_sigma } => {
                not_negative("sigma", sigma)?;
                blur_width("blur_sigma", blur_sigma)
            }
            Op::SigmaRampNoise {
                sigma_left,
                sigma_right,
            } => {
                not_negative("sigma_left", sigma_left)?;
                not_negative("sigma_right", sigma_right)
            }
            Op::Resize {
                kernel,
                out_width,
                out_height,
                phase_x,
                phase_y,
                ..
            } => {
                kernel
                    .validate()
                    .map_err(|e| Error(format!("{who}: {e}")))?;
                whole("out_width", out_width, 1, MAX_SIDE)?;
                whole("out_height", out_height, 1, MAX_SIDE)?;
                let phase = |field: &str, v: f64| {
                    check(v.abs() < MAX_PHASE, field, "between -2^31 and 2^31", v)
                };
                phase("phase_x", phase_x)?;
                phase("phase_y", phase_y)
            }
            Op::JpegLike {
                quality,
                grid_x,
                grid_y,
                ..
            } => {
                whole("quality", quality.into(), 1, 100)?;
                whole("grid_x", grid_x.into(), 0, 7)?;
                whole("grid_y", grid_y.into(), 0, 7)
            }
            Op::Quantize { bits } => whole("bits", bits.into(), 1, 16),
            Op::Video {
                bits,
                chroma,
                siting,
                ..
            } => video::check(bits, chroma, siting),
            Op::GaussianBlur { sigma } => blur_width("sigma", sigma),
            Op::Unsharp { sigma, amount } => {
                blur_width("sigma", sigma)?;
                finite("amount", amount)
            }
            Op::SincLowpass {
                cutoff, half_taps, ..
            } => {
                check(
                    cutoff > 0.0 && cutoff <= 0.5,
                    "cutoff",
                    "above 0 and at most 0.5",
                    cutoff,
                )?;
                whole("half_taps", half_taps, 0, MAX_HALF_TAPS)
            }
        }
    }

    /// Checks the parameters and runs the operator on `img`.
    pub fn apply(&self, img: &Image, ctx: &OpCtx) -> Result<Applied> {
        self.validate()?;
        let who = self.name();
        if img.data.is_empty() {
            bail!("{who}: the picture has no pixels");
        }
        require_finite(img, who, "input")?;
        let applied = match *self {
            Op::ToLinear => convert(img, Transfer::Linear, who)?,
            Op::ToSrgb => convert(img, Transfer::Srgb, who)?,
            Op::Clip { lo, hi } => clip(img, lo, hi),
            Op::GaussianNoise { sigma } => noise::gaussian(img, sigma, ctx),
            Op::PoissonNoise { peak } => noise::poisson(img, peak, None, who, ctx)?,
            Op::PoissonGaussianNoise { peak, read_sigma } => {
                noise::poisson(img, peak, Some(read_sigma), who, ctx)?
            }
            Op::ImpulseNoise {
                p,
                kind,
                salt_fraction,
                per_channel,
            } => noise::impulse(img, p, kind, salt_fraction, per_channel, ctx),
            Op::CorrelatedGaussianNoise { sigma, blur_sigma } => {
                noise::correlated_gaussian(img, sigma, blur_sigma, ctx)
            }
            Op::SigmaRampNoise {
                sigma_left,
                sigma_right,
            } => noise::sigma_ramp(img, sigma_left, sigma_right, ctx),
            Op::Resize {
                ref kernel,
                out_width,
                out_height,
                antialias,
                phase_x,
                phase_y,
                boundary,
            } => spatial::resize(
                img,
                kernel,
                (out_width, out_height),
                antialias,
                (phase_x, phase_y),
                boundary,
            ),
            Op::JpegLike {
                quality,
                chroma,
                grid_x,
                grid_y,
            } => jpeg::jpeg_like(img, quality, chroma, grid_x, grid_y)?,
            Op::Quantize { bits } => quantize::quantize(img, bits),
            Op::Video {
                matrix,
                range,
                bits,
                chroma,
                siting,
            } => video::video(img, matrix, range, bits, chroma, siting)?,
            Op::GaussianBlur { sigma } => spatial::filter(img, &gaussian_taps(sigma)),
            Op::Unsharp { sigma, amount } => spatial::unsharp(img, sigma, amount),
            Op::SincLowpass {
                cutoff,
                half_taps,
                window,
            } => spatial::filter(img, &sinc_lowpass_taps(cutoff, half_taps, window)),
        };
        require_finite(&applied.image, who, "output")?;
        Ok(applied)
    }
}

/// Comparisons instead of `min` and `max`, which leave the sign of a zero open.
fn clamp(v: f64, lo: f64, hi: f64) -> f64 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

fn truth_map(value: Value) -> Map<String, Value> {
    match value {
        Value::Object(map) => map,
        other => unreachable!("truth is always an object, got {other}"),
    }
}

fn require_finite(img: &Image, who: &str, which: &str) -> Result<()> {
    if let Some(i) = img.data.iter().position(|v| !v.is_finite()) {
        let pixel = i / img.channels;
        bail!(
            "{who}: {which} sample at x {}, y {} is {}",
            pixel % img.width,
            pixel / img.width,
            img.data[i]
        );
    }
    Ok(())
}

fn convert(img: &Image, target: Transfer, who: &str) -> Result<Applied> {
    if img.transfer == target {
        bail!("{who}: the picture is already {target:?}");
    }
    Ok(Applied::new(img.to_transfer(target), Map::new()))
}

fn clip(img: &Image, lo: f64, hi: f64) -> Applied {
    let image = img.map(|_, _, _, v| clamp(f64::from(v), lo, hi) as f32);
    let changed = image.data.iter().zip(&img.data).filter(|(a, b)| a != b);
    let fraction = changed.count() as f64 / img.data.len() as f64;
    Applied::new(image, truth_map(json!({ "clipped_fraction": fraction })))
}

/// What the manifest keeps about one step.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct OpRecord {
    pub index: u32,
    pub op: Op,
    pub transfer_in: Transfer,
    pub transfer_out: Transfer,
    pub keys: BTreeMap<String, String>,
    pub truth: Map<String, Value>,
    /// Names of the auxiliary arrays this step produced.
    pub aux: Vec<String>,
}

/// An auxiliary array and the step it came from.
#[derive(Clone, Debug, PartialEq)]
pub struct AuxArray {
    pub op_index: u32,
    pub name: String,
    pub array: Npy,
}

/// The degraded picture with the record of how it was made.
#[derive(Clone, Debug)]
pub struct PipelineOutput {
    pub image: Image,
    pub records: Vec<OpRecord>,
    pub aux: Vec<AuxArray>,
}

/// Runs `ops` in order; the position in the list is the operator index of the key.
pub fn run_pipeline(
    img: &Image,
    ops: &[Op],
    seed: u64,
    item_id: &str,
    frame: u32,
) -> Result<PipelineOutput> {
    let mut out = PipelineOutput {
        image: img.clone(),
        records: Vec::with_capacity(ops.len()),
        aux: Vec::new(),
    };
    for (op_index, op) in (0u32..).zip(ops) {
        let ctx = OpCtx {
            seed,
            item_id,
            op_index,
            frame,
        };
        let applied = op
            .apply(&out.image, &ctx)
            .map_err(|e| Error(format!("step {op_index}: {e}")))?;
        out.records.push(OpRecord {
            index: op_index,
            op: op.clone(),
            transfer_in: out.image.transfer,
            transfer_out: applied.image.transfer,
            keys: applied.keys.into_iter().collect(),
            truth: applied.truth,
            aux: applied.aux.iter().map(|(name, _)| name.clone()).collect(),
        });
        out.aux
            .extend(applied.aux.into_iter().map(|(name, array)| AuxArray {
                op_index,
                name,
                array,
            }));
        out.image = applied.image;
    }
    Ok(out)
}
