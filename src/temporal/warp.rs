//! Following scene points between frames (SPEC.md section 5, "Warp").

use crate::image::Image;
use crate::truth::Flow;

/// The four pixels around a continuous position and their blend weights.
pub(super) struct Taps {
    index: [usize; 4],
    weight: [f64; 4],
}

impl Taps {
    /// `None` when `(x, y)` lies outside the hull of the pixel centres of a
    /// `width` x `height` grid, or is not a number.
    pub(super) fn at(width: usize, height: usize, x: f64, y: f64) -> Option<Taps> {
        let (x0, x1, fx) = axis(width, x)?;
        let (y0, y1, fy) = axis(height, y)?;
        Some(Taps {
            index: [
                y0 * width + x0,
                y0 * width + x1,
                y1 * width + x0,
                y1 * width + x1,
            ],
            weight: [
                (1.0 - fx) * (1.0 - fy),
                fx * (1.0 - fy),
                (1.0 - fx) * fy,
                fx * fy,
            ],
        })
    }

    /// The blend of one of `channels` interleaved values per pixel.
    pub(super) fn blend(&self, data: &[f32], channels: usize, channel: usize) -> f64 {
        self.index
            .iter()
            .zip(self.weight)
            .map(|(&i, w)| w * f64::from(data[i * channels + channel]))
            .sum()
    }

    fn weight_sq(&self) -> f64 {
        self.weight.iter().map(|w| w * w).sum()
    }
}

/// The two pixels around `p` on an axis of `n` pixels, and how far `p` is from the first to the second.
fn axis(n: usize, p: f64) -> Option<(usize, usize, f64)> {
    let from_first_centre = p - 0.5;
    if !(0.0..=n as f64 - 1.0).contains(&from_first_centre) {
        return None;
    }
    let low = from_first_centre.floor();
    let i = low as usize;
    // On the last centre the second pixel would be outside; its weight is 0 there.
    Some((i, (i + 1).min(n - 1), from_first_centre - low))
}

/// The taps that `flow` points to from the centre of pixel `(x, y)`.
pub(super) fn follow(flow: &Flow, x: usize, y: usize) -> Option<Taps> {
    let (dx, dy) = flow.get(x, y);
    Taps::at(
        flow.width,
        flow.height,
        x as f64 + 0.5 + f64::from(dx),
        y as f64 + 0.5 + f64::from(dy),
    )
}

/// A picture lined up with the next frame.
pub struct Warped {
    /// One channel; 0 where `valid` is false.
    pub image: Image,
    /// False where the sample position leaves the hull of pixel centres.
    pub valid: Vec<bool>,
    /// Sum of the squared blend weights, the share of white-noise variance
    /// that survives the blend; 0 where `valid` is false.
    pub weight_sq: Vec<f32>,
}

/// Bilinear backward warp of a one-channel picture: `out(p) = img(p + flow(p))`.
pub fn warp(img: &Image, flow: &Flow) -> Warped {
    assert_eq!(img.channels, 1, "warp takes a one-channel picture");
    assert_eq!(
        (img.width, img.height),
        (flow.width, flow.height),
        "warp needs one motion vector per pixel"
    );
    let mut out = Warped {
        image: Image::new(img.width, img.height, 1, img.transfer),
        valid: vec![false; img.data.len()],
        weight_sq: vec![0.0; img.data.len()],
    };
    for y in 0..img.height {
        for x in 0..img.width {
            if let Some(taps) = follow(flow, x, y) {
                let i = y * img.width + x;
                out.image.data[i] = taps.blend(&img.data, 1, 0) as f32;
                out.valid[i] = true;
                out.weight_sq[i] = taps.weight_sq() as f32;
            }
        }
    }
    out
}

/// A one-channel picture at a continuous position; `None` outside the hull of pixel centres.
pub fn sample_bilinear(img: &Image, x: f64, y: f64) -> Option<f64> {
    assert_eq!(
        img.channels, 1,
        "sample_bilinear takes a one-channel picture"
    );
    Taps::at(img.width, img.height, x, y).map(|taps| taps.blend(&img.data, 1, 0))
}
