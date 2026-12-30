//! The picture type every operator reads and writes (SPEC.md section 1).

use crate::bail;
use crate::error::Result;
use crate::sha256;
use serde::{Deserialize, Serialize};

/// The largest width or height a recipe may ask for. It keeps every product of
/// sizes far from overflow and still covers 7680 x 4320 frames twice over.
pub const MAX_SIDE: usize = 16_384;

/// How sample values relate to light. Operators name the one they need, and
/// a pipeline converts only through explicit steps, so a recipe can never
/// add noise or resample in a domain it did not state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Transfer {
    /// Values are proportional to light.
    Linear,
    /// Values are sRGB-encoded (IEC 61966-2-1), as stored in ordinary PNG files.
    Srgb,
}

/// A picture: `height` rows of `width` pixels of `channels` interleaved
/// 32-bit floats, top row first. 0 is black and 1 is white; values outside
/// that range are allowed until an explicit clip or quantize step.
#[derive(Clone, Debug, PartialEq)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub channels: usize,
    pub transfer: Transfer,
    pub data: Vec<f32>,
}

/// Rec. 709 luma weights.
pub const LUMA: [f64; 3] = [0.2126, 0.7152, 0.0722];

/// sRGB encoding of a linear value. Odd-symmetric below zero so that noise
/// which dips under black survives a round trip.
pub fn srgb_encode(c: f64) -> f64 {
    if c < 0.0 {
        -srgb_encode(-c)
    } else if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * libm::pow(c, 1.0 / 2.4) - 0.055
    }
}

/// The inverse of [`srgb_encode`].
pub fn srgb_decode(s: f64) -> f64 {
    if s < 0.0 {
        -srgb_decode(-s)
    } else if s <= 0.040_45 {
        s / 12.92
    } else {
        libm::pow((s + 0.055) / 1.055, 2.4)
    }
}

impl Image {
    pub fn new(width: usize, height: usize, channels: usize, transfer: Transfer) -> Self {
        assert!(
            channels == 1 || channels == 3,
            "1 or 3 channels, got {channels}"
        );
        Image {
            width,
            height,
            channels,
            transfer,
            data: vec![0.0; width * height * channels],
        }
    }

    pub fn from_fn(
        width: usize,
        height: usize,
        channels: usize,
        transfer: Transfer,
        mut f: impl FnMut(usize, usize, usize) -> f32,
    ) -> Self {
        let mut img = Image::new(width, height, channels, transfer);
        for y in 0..height {
            for x in 0..width {
                for c in 0..channels {
                    img.data[(y * width + x) * channels + c] = f(x, y, c);
                }
            }
        }
        img
    }

    pub fn index(&self, x: usize, y: usize, c: usize) -> usize {
        debug_assert!(x < self.width && y < self.height && c < self.channels);
        (y * self.width + x) * self.channels + c
    }

    pub fn get(&self, x: usize, y: usize, c: usize) -> f32 {
        self.data[self.index(x, y, c)]
    }

    pub fn set(&mut self, x: usize, y: usize, c: usize, v: f32) {
        let i = self.index(x, y, c);
        self.data[i] = v;
    }

    /// A picture of the same shape and transfer with every sample mapped by `f(x, y, c, value)`.
    pub fn map(&self, mut f: impl FnMut(usize, usize, usize, f32) -> f32) -> Image {
        Image::from_fn(
            self.width,
            self.height,
            self.channels,
            self.transfer,
            |x, y, c| f(x, y, c, self.get(x, y, c)),
        )
    }

    /// The same picture in another transfer; a no-op when it already is.
    pub fn to_transfer(&self, target: Transfer) -> Image {
        let convert: fn(f64) -> f64 = match (self.transfer, target) {
            (Transfer::Linear, Transfer::Srgb) => srgb_encode,
            (Transfer::Srgb, Transfer::Linear) => srgb_decode,
            _ => return self.clone(),
        };
        let mut out = self.map(|_, _, _, v| convert(f64::from(v)) as f32);
        out.transfer = target;
        out
    }

    /// One-channel luma (Rec. 709 weights on the stored values).
    pub fn luma(&self) -> Image {
        if self.channels == 1 {
            return self.clone();
        }
        Image::from_fn(self.width, self.height, 1, self.transfer, |x, y, _| {
            (0..3)
                .map(|c| LUMA[c] * f64::from(self.get(x, y, c)))
                .sum::<f64>() as f32
        })
    }

    /// Fails unless the picture is in `needed`; `who` names the operator for the message.
    pub fn require(&self, needed: Transfer, who: &str) -> Result<()> {
        if self.transfer != needed {
            bail!(
                "{who} needs {needed:?} samples but the picture is {:?}; add a to_linear or to_srgb step before it",
                self.transfer
            );
        }
        Ok(())
    }

    /// Fails unless `other` has the same width, height and channel count.
    pub fn require_same_shape(&self, other: &Image, who: &str) -> Result<()> {
        if (self.width, self.height, self.channels) != (other.width, other.height, other.channels) {
            bail!(
                "{who}: shapes differ, {}x{}x{} against {}x{}x{}",
                self.width,
                self.height,
                self.channels,
                other.width,
                other.height,
                other.channels
            );
        }
        Ok(())
    }

    /// The samples as little-endian bytes, the payload of a `.npy` file.
    pub fn le_bytes(&self) -> Vec<u8> {
        self.data.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// SHA-256 of the samples: two pictures agree on it only if every bit agrees.
    pub fn sample_hash(&self) -> String {
        sha256::hex(&self.le_bytes())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Values from IEC 61966-2-1: mid grey 0.5 encodes near 0.7354, and 0.2140
    // linear is the sRGB value 0.5.
    #[test]
    fn srgb_reference_points() {
        assert!((srgb_encode(0.5) - 0.735_356_98).abs() < 1e-7);
        assert!((srgb_decode(0.5) - 0.214_041_14).abs() < 1e-7);
        assert_eq!(srgb_encode(0.0), 0.0);
        assert!((srgb_encode(1.0) - 1.0).abs() < 1e-12);
        // The standard's two pieces meet with a jump of about 3e-8 at the threshold.
        let lo = srgb_encode(0.003_130_8);
        let hi = srgb_encode(0.003_130_800_1);
        assert!((hi - lo).abs() < 1e-6);
    }

    #[test]
    fn srgb_round_trips_and_is_odd() {
        for i in -20..=40 {
            let c = f64::from(i) / 20.0;
            assert!((srgb_decode(srgb_encode(c)) - c).abs() < 1e-12, "at {c}");
            assert_eq!(srgb_encode(-c), -srgb_encode(c));
        }
    }

    #[test]
    fn transfer_conversion_tags_and_values() {
        let lin = Image::from_fn(2, 1, 1, Transfer::Linear, |x, _, _| [0.0, 0.5][x]);
        let enc = lin.to_transfer(Transfer::Srgb);
        assert_eq!(enc.transfer, Transfer::Srgb);
        assert!((enc.get(1, 0, 0) - 0.735_357).abs() < 1e-6);
        assert_eq!(lin.to_transfer(Transfer::Linear), lin);
        assert!(lin.require(Transfer::Srgb, "jpeg_like").is_err());
        assert!(enc.require(Transfer::Srgb, "jpeg_like").is_ok());
    }

    #[test]
    fn luma_weights_sum_to_one() {
        let white = Image::from_fn(1, 1, 3, Transfer::Linear, |_, _, _| 1.0);
        assert!((white.luma().get(0, 0, 0) - 1.0).abs() < 1e-6);
        let green = Image::from_fn(1, 1, 3, Transfer::Linear, |_, _, c| [0.0, 1.0, 0.0][c]);
        assert!((green.luma().get(0, 0, 0) - 0.7152).abs() < 1e-6);
    }

    #[test]
    fn hash_sees_one_changed_bit() {
        let a = Image::from_fn(4, 4, 3, Transfer::Linear, |x, y, c| {
            (x + y + c) as f32 / 9.0
        });
        let mut b = a.clone();
        assert_eq!(a.sample_hash(), b.sample_hash());
        b.data[5] = f32::from_bits(b.data[5].to_bits() ^ 1);
        assert_ne!(a.sample_hash(), b.sample_hash());
    }
}
