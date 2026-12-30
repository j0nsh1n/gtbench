//! Rounding to a fixed number of levels (SPEC.md section 3.9).

use super::{clamp, truth_map, Applied};
use crate::image::Image;
use crate::npy::Npy;
use serde_json::json;

pub(super) fn quantize(img: &Image, bits: u8) -> Applied {
    let top = f64::from((1u32 << bits) - 1);
    let level = |v: f32| (clamp(f64::from(v), 0.0, 1.0) * top + 0.5).floor();
    let levels: Vec<f64> = img.data.iter().map(|&v| level(v)).collect();

    let pixel = |x: usize, y: usize| {
        let at = img.index(x, y, 0);
        &levels[at..at + img.channels]
    };
    let mut edges = Vec::with_capacity(img.width * img.height);
    for y in 0..img.height {
        for x in 0..img.width {
            let right = x + 1 < img.width && pixel(x, y) != pixel(x + 1, y);
            let below = y + 1 < img.height && pixel(x, y) != pixel(x, y + 1);
            edges.push(u8::from(right || below));
        }
    }

    let step = 1.0 / top;
    Applied {
        image: img.map(|x, y, c, _| (levels[img.index(x, y, c)] / top) as f32),
        truth: truth_map(json!({
            "levels": 1u32 << bits,
            "step": step,
            "uniform_error_sigma": step / 12f64.sqrt(),
        })),
        aux: vec![(
            "band_edges".into(),
            Npy::u8(vec![img.height, img.width], edges),
        )],
        keys: Vec::new(),
    }
}
