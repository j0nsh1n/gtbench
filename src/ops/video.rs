//! A picture stored as uncompressed video and read back (SPEC.md section 3.11).

use super::{clamp, truth_map, Applied};
use crate::bail;
use crate::error::Result;
use crate::image::{Image, Transfer};
use serde::{Deserialize, Serialize};
use serde_json::json;

/// The weights that split a picture into luma and colour difference.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Matrix {
    Bt601,
    Bt709,
    Bt2020,
}

impl Matrix {
    /// `(K_R, K_B)`.
    fn weights(self) -> (f64, f64) {
        match self {
            Matrix::Bt601 => (0.299, 0.114),
            Matrix::Bt709 => (0.2126, 0.0722),
            Matrix::Bt2020 => (0.2627, 0.0593),
        }
    }
}

/// Which code values stand for black and white.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Range {
    Limited,
    Full,
}

/// How many colour samples a video keeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Subsampling {
    #[serde(rename = "444")]
    Cs444,
    /// Half as many across.
    #[serde(rename = "422")]
    Cs422,
    /// Half as many across and down.
    #[serde(rename = "420")]
    Cs420,
}

/// Where a chroma sample sits among the luma samples it stands for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Siting {
    Left,
    Center,
    TopLeft,
}

pub(super) fn check(bits: u8, chroma: Subsampling, siting: Option<Siting>) -> Result<()> {
    if bits != 8 && bits != 10 {
        bail!("video: bits must be 8 or 10, got {bits}");
    }
    match (chroma, siting) {
        (Subsampling::Cs444, Some(_)) => bail!("video: siting is not allowed with chroma 444"),
        (Subsampling::Cs422 | Subsampling::Cs420, None) => {
            bail!("video: siting is required with chroma 422 and 420")
        }
        (Subsampling::Cs422, Some(Siting::TopLeft)) => {
            bail!("video: siting top_left is only for chroma 420")
        }
        _ => Ok(()),
    }
}

/// The code values of one kind of sample: `(scale * v + zero) * factor`, rounded.
#[derive(Clone, Copy)]
struct Code {
    scale: f64,
    zero: f64,
    factor: f64,
    max: f64,
}

impl Code {
    /// Steps 4 and 5: the number that comes back from the code value of `v`.
    fn round_trip(self, v: f64) -> f64 {
        let code = ((self.scale * v + self.zero) * self.factor + 0.5)
            .floor()
            .max(0.0)
            .min(self.max);
        (code / self.factor - self.zero) / self.scale
    }

    fn step(self) -> f64 {
        1.0 / (self.scale * self.factor)
    }
}

/// The codes of luma and of colour difference.
fn codes(range: Range, bits: u8) -> (Code, Code) {
    let max = f64::from((1u32 << bits) - 1);
    let code = |scale, zero, factor| Code {
        scale,
        zero,
        factor,
        max,
    };
    match range {
        Range::Limited => {
            let q = f64::from(1u32 << (bits - 8));
            (code(219.0, 16.0, q), code(224.0, 128.0, q))
        }
        Range::Full => {
            let half = f64::from(1u32 << (bits - 1));
            (code(max, 0.0, 1.0), code(max, half, 1.0))
        }
    }
}

#[derive(Clone, Copy)]
enum Axis {
    Across,
    Down,
}

/// One colour difference signal, row by row.
struct Plane {
    width: usize,
    height: usize,
    data: Vec<f64>,
}

impl Plane {
    /// A plane with `len` samples along `axis`, each made from the line of
    /// samples through it. An index outside the line takes the nearest inside.
    fn resampled(
        &self,
        axis: Axis,
        len: usize,
        f: impl Fn(&dyn Fn(isize) -> f64, usize) -> f64,
    ) -> Plane {
        let (width, height, old) = match axis {
            Axis::Across => (len, self.height, self.width),
            Axis::Down => (self.width, len, self.height),
        };
        let data = (0..width * height)
            .map(|i| {
                let (x, y) = (i % width, i / width);
                let at = |k: isize| {
                    let k = k.clamp(0, old as isize - 1) as usize;
                    match axis {
                        Axis::Across => self.data[y * self.width + k],
                        Axis::Down => self.data[k * self.width + x],
                    }
                };
                let k = match axis {
                    Axis::Across => x,
                    Axis::Down => y,
                };
                f(&at, k)
            })
            .collect();
        Plane {
            width,
            height,
            data,
        }
    }

    /// Step 3 along one axis; `on` puts sample `k` on luma sample `2k`.
    fn halved(&self, axis: Axis, on: bool) -> Plane {
        let old = match axis {
            Axis::Across => self.width,
            Axis::Down => self.height,
        };
        self.resampled(axis, old.div_ceil(2), |at, k| {
            let i = 2 * k as isize;
            if on {
                (at(i - 1) + 2.0 * at(i) + at(i + 1)) / 4.0
            } else {
                (at(i) + at(i + 1)) / 2.0
            }
        })
    }

    /// Step 6 along one axis, back to `len` samples.
    fn doubled(&self, axis: Axis, on: bool, len: usize) -> Plane {
        self.resampled(axis, len, |at, i| {
            let k = (i / 2) as isize;
            match (on, i % 2) {
                (true, 0) => at(k),
                (true, _) => (at(k) + at(k + 1)) / 2.0,
                (false, 0) => (at(k - 1) + 3.0 * at(k)) / 4.0,
                (false, _) => (3.0 * at(k) + at(k + 1)) / 4.0,
            }
        })
    }
}

/// How far outside [0, 1] a sample must lie to count as clipped, so that
/// rounding in the last bit of 64 does not.
const CLIP_TOLERANCE: f64 = 1e-9;

pub(super) fn video(
    img: &Image,
    matrix: Matrix,
    range: Range,
    bits: u8,
    chroma: Subsampling,
    siting: Option<Siting>,
) -> Result<Applied> {
    img.require(Transfer::Srgb, "video")?;
    let (luma_code, chroma_code) = codes(range, bits);
    let v = |x: usize, y: usize, c: usize| clamp(f64::from(img.get(x, y, c)), 0.0, 1.0);
    let done = |image, truth| Applied {
        image,
        truth: truth_map(truth),
        aux: Vec::new(),
        keys: Vec::new(),
    };

    if img.channels == 1 {
        let image = img.map(|x, y, c, _| clamp(luma_code.round_trip(v(x, y, c)), 0.0, 1.0) as f32);
        let truth = json!({ "luma_step": luma_code.step(), "clipped_fraction": 0.0 });
        return Ok(done(image, truth));
    }

    let (width, height) = (img.width, img.height);
    let (k_r, k_b) = matrix.weights();
    let halve_x = chroma != Subsampling::Cs444;
    let halve_y = chroma == Subsampling::Cs420;
    let on_x = siting != Some(Siting::Center);
    let on_y = siting == Some(Siting::TopLeft);

    let mut luma = Vec::with_capacity(width * height);
    let mut c_b = Vec::with_capacity(width * height);
    let mut c_r = Vec::with_capacity(width * height);
    for y in 0..height {
        for x in 0..width {
            let (r, g, b) = (v(x, y, 0), v(x, y, 1), v(x, y, 2));
            let level = g + k_r * (r - g) + k_b * (b - g);
            luma.push(luma_code.round_trip(level));
            c_b.push((b - level) / (2.0 * (1.0 - k_b)));
            c_r.push((r - level) / (2.0 * (1.0 - k_r)));
        }
    }

    // Returns the signal at full size again, and the size it was stored at.
    let store = |data: Vec<f64>| {
        let mut plane = Plane {
            width,
            height,
            data,
        };
        if halve_x {
            plane = plane.halved(Axis::Across, on_x);
        }
        if halve_y {
            plane = plane.halved(Axis::Down, on_y);
        }
        let size = (plane.width, plane.height);
        for value in &mut plane.data {
            *value = chroma_code.round_trip(*value);
        }
        if halve_y {
            plane = plane.doubled(Axis::Down, on_y, height);
        }
        if halve_x {
            plane = plane.doubled(Axis::Across, on_x, width);
        }
        (plane.data, size)
    };
    let (c_b, (chroma_width, chroma_height)) = store(c_b);
    let (c_r, _) = store(c_r);

    let mut clipped = 0usize;
    let mut image = Image::new(width, height, 3, Transfer::Srgb);
    for y in 0..height {
        for x in 0..width {
            let i = y * width + x;
            let d_r = 2.0 * (1.0 - k_r) * c_r[i];
            let d_b = 2.0 * (1.0 - k_b) * c_b[i];
            let rgb = [
                luma[i] + d_r,
                luma[i] - (k_r * d_r + k_b * d_b) / (1.0 - k_r - k_b),
                luma[i] + d_b,
            ];
            for (c, value) in rgb.into_iter().enumerate() {
                clipped += usize::from(value < -CLIP_TOLERANCE || value > 1.0 + CLIP_TOLERANCE);
                image.set(x, y, c, clamp(value, 0.0, 1.0) as f32);
            }
        }
    }

    let offset = |halved: bool, on: bool| if halved && !on { 0.5 } else { 0.0 };
    let truth = json!({
        "k_r": k_r,
        "k_b": k_b,
        "luma_step": luma_code.step(),
        "chroma_step": chroma_code.step(),
        "chroma_width": chroma_width,
        "chroma_height": chroma_height,
        "offset_x": offset(halve_x, on_x),
        "offset_y": offset(halve_y, on_y),
        "clipped_fraction": clipped as f64 / image.data.len() as f64,
    });
    Ok(done(image, truth))
}
