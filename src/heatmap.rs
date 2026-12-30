//! Colour pictures of error maps, for people to look at.

use crate::image::{Image, Transfer};

/// Evenly spaced anchors of the ramp, as 8-bit sRGB: eight points of
/// matplotlib's "inferno" colour map, which is released under CC0.
const RAMP: [[u8; 3]; 8] = [
    [0, 0, 4],
    [40, 11, 84],
    [101, 21, 110],
    [159, 42, 99],
    [212, 72, 66],
    [245, 125, 21],
    [250, 193, 39],
    [252, 255, 164],
];

/// Three-channel sRGB picture of `|value| / vmax` through a dark-to-bright
/// colour ramp whose lightness only rises. A NaN shows as the brightest colour.
pub fn colorize(values: &Image, vmax: f64) -> Image {
    assert_eq!(values.channels, 1, "colorize takes a one-channel picture");
    assert!(vmax >= 0.0, "vmax must not be negative, got {vmax}");
    Image::from_fn(values.width, values.height, 3, Transfer::Srgb, |x, y, c| {
        let v = f64::from(values.get(x, y, 0)).abs();
        // An all-zero map may come with its own maximum, 0, as vmax.
        let share = if v == 0.0 { 0.0 } else { (v / vmax).min(1.0) };
        ramp(share, c) as f32
    })
}

/// Channel `c` of the ramp at `share` in [0, 1].
fn ramp(share: f64, c: usize) -> f64 {
    let at = share * (RAMP.len() - 1) as f64;
    let i = (at as usize).min(RAMP.len() - 2);
    let f = at - i as f64;
    let (low, high) = (f64::from(RAMP[i][c]), f64::from(RAMP[i + 1][c]));
    (low * (1.0 - f) + high * f) / 255.0
}
