//! The lossy steps of baseline JPEG (SPEC.md section 3.8).

use super::{clamp, truth_map, Applied};
use crate::error::Result;
use crate::image::{Image, Transfer};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::f64::consts::{FRAC_1_SQRT_2, PI};

/// Whether the colour planes keep full resolution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Chroma {
    /// Full resolution.
    #[default]
    #[serde(rename = "444")]
    Full,
    /// One colour sample per 2x2 pixels.
    #[serde(rename = "420")]
    Half,
}

type Block = [f64; 64];

/// ITU-T T.81 Annex K, table K.1.
const LUMA_TABLE: [u32; 64] = [
    16, 11, 10, 16, 24, 40, 51, 61, //
    12, 12, 14, 19, 26, 58, 60, 55, //
    14, 13, 16, 24, 40, 57, 69, 56, //
    14, 17, 22, 29, 51, 87, 80, 62, //
    18, 22, 37, 56, 68, 109, 103, 77, //
    24, 35, 55, 64, 81, 104, 113, 92, //
    49, 64, 78, 87, 103, 121, 120, 101, //
    72, 92, 95, 98, 112, 100, 103, 99,
];

/// ITU-T T.81 Annex K, table K.2.
const CHROMA_TABLE: [u32; 64] = [
    17, 18, 24, 47, 99, 99, 99, 99, //
    18, 21, 26, 66, 99, 99, 99, 99, //
    24, 26, 56, 99, 99, 99, 99, 99, //
    47, 66, 99, 99, 99, 99, 99, 99, //
    99, 99, 99, 99, 99, 99, 99, 99, //
    99, 99, 99, 99, 99, 99, 99, 99, //
    99, 99, 99, 99, 99, 99, 99, 99, //
    99, 99, 99, 99, 99, 99, 99, 99,
];

fn scaled_table(base: &[u32; 64], quality: u8) -> [u32; 64] {
    let q = u32::from(quality);
    let scale = if q < 50 { 5000 / q } else { 200 - 2 * q };
    base.map(|t| ((t * scale + 50) / 100).clamp(1, 255))
}

/// The orthonormal 8-point DCT-II, `basis[frequency][position]`.
struct Dct {
    basis: [[f64; 8]; 8],
}

impl Dct {
    fn new() -> Self {
        let mut basis = [[0.0; 8]; 8];
        for (u, row) in basis.iter_mut().enumerate() {
            let c = if u == 0 { FRAC_1_SQRT_2 } else { 1.0 };
            for (x, b) in row.iter_mut().enumerate() {
                *b = 0.5 * c * libm::cos((2 * x + 1) as f64 * u as f64 * PI / 16.0);
            }
        }
        Dct { basis }
    }

    /// Samples in rows of x to coefficients in rows of u (horizontal frequency).
    fn forward(&self, f: &Block) -> Block {
        let d = &self.basis;
        let rows = block(|y, u| (0..8).map(|x| d[u][x] * f[y * 8 + x]).sum());
        block(|v, u| (0..8).map(|y| d[v][y] * rows[y * 8 + u]).sum())
    }

    fn inverse(&self, coef: &Block) -> Block {
        let d = &self.basis;
        let rows = block(|v, x| (0..8).map(|u| d[u][x] * coef[v * 8 + u]).sum());
        block(|y, x| (0..8).map(|v| d[v][y] * rows[v * 8 + x]).sum())
    }
}

fn block(f: impl Fn(usize, usize) -> f64) -> Block {
    std::array::from_fn(|i| f(i / 8, i % 8))
}

/// One component; both sides are multiples of 8 once it reaches [`Plane::code`].
struct Plane {
    width: usize,
    height: usize,
    data: Vec<f64>,
}

impl Plane {
    fn from_fn(width: usize, height: usize, f: impl Fn(usize, usize) -> f64) -> Self {
        let data = (0..width * height)
            .map(|i| f(i % width, i / width))
            .collect();
        Plane {
            width,
            height,
            data,
        }
    }

    fn at(&self, x: usize, y: usize) -> f64 {
        self.data[y * self.width + x]
    }

    /// The mean of every 2x2 cell.
    fn halved(&self) -> Plane {
        Plane::from_fn(self.width / 2, self.height / 2, |x, y| {
            let (x, y) = (2 * x, 2 * y);
            (self.at(x, y) + self.at(x + 1, y) + self.at(x, y + 1) + self.at(x + 1, y + 1)) / 4.0
        })
    }

    /// Transforms, quantizes and restores every 8x8 block in place.
    fn code(&mut self, dct: &Dct, table: &[u32; 64]) {
        for top in (0..self.height).step_by(8) {
            for left in (0..self.width).step_by(8) {
                let mut coef = dct.forward(&block(|y, x| self.at(left + x, top + y) - 128.0));
                for (f, &q) in coef.iter_mut().zip(table) {
                    let q = f64::from(q);
                    // f64::round takes halves away from zero, as the spec asks.
                    *f = q * (*f / q).round();
                }
                for (i, v) in dct.inverse(&coef).iter().enumerate() {
                    self.data[(top + i / 8) * self.width + left + i % 8] = v + 128.0;
                }
            }
        }
    }
}

pub(super) fn jpeg_like(
    img: &Image,
    quality: u8,
    chroma: Chroma,
    grid_x: u8,
    grid_y: u8,
) -> Result<Applied> {
    img.require(Transfer::Srgb, "jpeg_like")?;
    let left = (8 - usize::from(grid_x)) % 8;
    let top = (8 - usize::from(grid_y)) % 8;
    let width = (left + img.width).next_multiple_of(16);
    let height = (top + img.height).next_multiple_of(16);
    let level = |x: usize, y: usize, c: usize| {
        let x = x.saturating_sub(left).min(img.width - 1);
        let y = y.saturating_sub(top).min(img.height - 1);
        255.0 * clamp(f64::from(img.get(x, y, c)), 0.0, 1.0)
    };

    let dct = Dct::new();
    let luma_table = scaled_table(&LUMA_TABLE, quality);
    let chroma_table = scaled_table(&CHROMA_TABLE, quality);
    let coded = |mut plane: Plane, table: &[u32; 64]| {
        plane.code(&dct, table);
        plane
    };

    let image = if img.channels == 1 {
        let luma = coded(
            Plane::from_fn(width, height, |x, y| level(x, y, 0)),
            &luma_table,
        );
        img.map(|x, y, _, _| to_sample(luma.at(x + left, y + top)))
    } else {
        let mix = |offset: f64, w: [f64; 3]| {
            Plane::from_fn(width, height, |x, y| {
                offset + w[0] * level(x, y, 0) + w[1] * level(x, y, 1) + w[2] * level(x, y, 2)
            })
        };
        let shrink = match chroma {
            Chroma::Full => 1,
            Chroma::Half => 2,
        };
        let colour = |w: [f64; 3]| {
            let full = mix(128.0, w);
            let plane = match chroma {
                Chroma::Full => full,
                Chroma::Half => full.halved(),
            };
            coded(plane, &chroma_table)
        };
        let luma = coded(mix(0.0, [0.299, 0.587, 0.114]), &luma_table);
        let cb = colour([-0.168736, -0.331264, 0.5]);
        let cr = colour([0.5, -0.418688, -0.081312]);
        img.map(|x, y, c, _| {
            let (x, y) = (x + left, y + top);
            let luma = luma.at(x, y);
            let cb = cb.at(x / shrink, y / shrink) - 128.0;
            let cr = cr.at(x / shrink, y / shrink) - 128.0;
            to_sample(match c {
                0 => luma + 1.402 * cr,
                1 => luma - 0.344136 * cb - 0.714136 * cr,
                _ => luma + 1.772 * cb,
            })
        })
    };

    Ok(Applied {
        image,
        truth: truth_map(json!({
            "quality": quality,
            "chroma": chroma,
            "grid_x": grid_x,
            "grid_y": grid_y,
            "luma_table": luma_table.to_vec(),
            "chroma_table": chroma_table.to_vec(),
        })),
        aux: Vec::new(),
        keys: Vec::new(),
    })
}

fn to_sample(level: f64) -> f32 {
    (clamp(level, 0.0, 255.0) / 255.0) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn textured() -> Block {
        block(|y, x| ((x * 37 + y * 91 + x * y * 13) % 256) as f64 - 128.0)
    }

    #[test]
    fn dct_is_orthonormal() {
        let dct = Dct::new();
        let f = textured();
        let coef = dct.forward(&f);
        for (a, b) in f.iter().zip(&dct.inverse(&coef)) {
            assert!((a - b).abs() < 1e-9, "{a} came back as {b}");
        }
        let energy = |b: &Block| b.iter().map(|v| v * v).sum::<f64>();
        // Around 3.5e5 in total, so 1e-6 is a relative error of 3e-12.
        assert!((energy(&f) - energy(&coef)).abs() < 1e-6);
    }

    // The two-dimensional formula of the spec, written out as it stands there.
    #[test]
    fn dct_matches_the_written_formula() {
        let f = textured();
        let coef = Dct::new().forward(&f);
        for v in 0..8 {
            for u in 0..8 {
                let c = |k: usize| if k == 0 { FRAC_1_SQRT_2 } else { 1.0 };
                let angle = |p: usize, k: usize| ((2 * p + 1) * k) as f64 * PI / 16.0;
                let mut sum = 0.0;
                for y in 0..8 {
                    for x in 0..8 {
                        sum += f[y * 8 + x] * angle(x, u).cos() * angle(y, v).cos();
                    }
                }
                let expected = 0.25 * c(u) * c(v) * sum;
                assert!((coef[v * 8 + u] - expected).abs() < 1e-9, "F({u}, {v})");
            }
        }
    }
}
