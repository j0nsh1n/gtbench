//! The JPEG-like operator: tables, rounding, block grid and colour planes.

use gtbench::image::{Image, Transfer};
use gtbench::ops::{Applied, Chroma, Op, OpCtx};
use std::f64::consts::PI;

const CTX: OpCtx = OpCtx {
    seed: 1,
    item_id: "jpeg-tests",
    op_index: 0,
    frame: 0,
};

/// ITU-T T.81 table K.1, typed from the standard and checked against the
/// tables Pillow writes at quality 50.
const K1: [u64; 64] = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113,
    92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
];

/// Table K.2 is 99 outside its top left corner.
const K2_CORNER: [[u64; 4]; 4] = [
    [17, 18, 24, 47],
    [18, 21, 26, 66],
    [24, 26, 56, 99],
    [47, 66, 99, 99],
];

fn jpeg_on_grid(img: &Image, quality: u8, chroma: Chroma, grid_x: u8, grid_y: u8) -> Applied {
    let op = Op::JpegLike {
        quality,
        chroma,
        grid_x,
        grid_y,
    };
    op.apply(img, &CTX).unwrap()
}

fn jpeg(img: &Image, quality: u8, chroma: Chroma) -> Applied {
    jpeg_on_grid(img, quality, chroma, 0, 0)
}

/// A picture from levels on the 0 to 255 scale.
fn levels(
    width: usize,
    height: usize,
    channels: usize,
    f: impl Fn(usize, usize, usize) -> f64,
) -> Image {
    Image::from_fn(width, height, channels, Transfer::Srgb, |x, y, c| {
        (f(x, y, c) / 255.0) as f32
    })
}

fn level_at(img: &Image, x: usize, y: usize, c: usize) -> f64 {
    255.0 * f64::from(img.get(x, y, c))
}

fn table(a: &Applied, name: &str) -> Vec<u64> {
    serde_json::from_value(a.truth[name].clone()).unwrap()
}

#[test]
fn tables_scale_with_quality() {
    let grey = levels(8, 8, 1, |_, _, _| 128.0);
    let at = |quality| {
        let a = jpeg(&grey, quality, Chroma::Full);
        (table(&a, "luma_table"), table(&a, "chroma_table"))
    };
    let (luma, chroma) = at(50);
    assert_eq!(luma, K1);
    for (i, &q) in chroma.iter().enumerate() {
        let (row, col) = (i / 8, i % 8);
        let want = if row < 4 && col < 4 {
            K2_CORNER[row][col]
        } else {
            99
        };
        assert_eq!(q, want, "chroma entry {i}");
    }
    let (luma, chroma) = at(100);
    assert!(luma.iter().chain(&chroma).all(|&q| q == 1));
    // Quality 90: S = 20, floor((16 * 20 + 50) / 100) = 3.
    assert_eq!(at(90).0[0], 3);
    // Quality 10: S = 500, floor((16 * 500 + 50) / 100) = 80.
    let (luma, chroma) = at(10);
    assert_eq!(luma[0], 80);
    assert_eq!(luma.iter().chain(&chroma).max(), Some(&255));
}

#[test]
fn flat_grey_lands_on_the_dc_steps() {
    // The DC term is 8 (v - 128) and its step 16, so v moves to 128 + 2 round((v - 128) / 2).
    for (v, want) in [
        (130.0, 130.0),
        (131.2, 132.0),
        (130.6, 130.0),
        (125.1, 126.0),
        (0.0, 0.0),
    ] {
        // 13x11 needs padding on two sides.
        let out = jpeg(&levels(13, 11, 1, |_, _, _| v), 50, Chroma::Full).image;
        assert_eq!((out.width, out.height), (13, 11));
        for y in 0..11 {
            for x in 0..13 {
                let got = level_at(&out, x, y, 0);
                assert!((got - want).abs() < 1e-4, "{v} became {got}");
            }
        }
    }
}

// A cosine of frequency 7 and amplitude A has one coefficient, 4 sqrt(2) A.
// With 33 in it, the across entry 61 rounds up (33 / 61 = 0.54) and the down
// entry 72 rounds to nothing (33 / 72 = 0.46), so swapped axes would show.
#[test]
fn table_rows_are_vertical_frequencies() {
    let amplitude = 33.0 / 32f64.sqrt();
    let wave = |p: usize| amplitude * ((2 * p + 1) as f64 * 7.0 * PI / 16.0).cos();
    let across = jpeg(
        &levels(8, 8, 1, |x, _, _| 128.0 + wave(x)),
        50,
        Chroma::Full,
    );
    let down = jpeg(
        &levels(8, 8, 1, |_, y, _| 128.0 + wave(y)),
        50,
        Chroma::Full,
    );
    for i in 0..8 {
        let kept = 128.0 + wave(i) * 61.0 / 33.0;
        assert!((level_at(&across.image, i, 3, 0) - kept).abs() < 1e-4);
        assert!((level_at(&down.image, 3, i, 0) - 128.0).abs() < 1e-4);
    }
}

/// Mean absolute step between columns, (across block edges, elsewhere).
fn column_jumps(img: &Image, grid_x: usize) -> (f64, f64) {
    let (mut edge, mut inside) = (Vec::new(), Vec::new());
    for y in 0..img.height {
        for x in 1..img.width {
            let jump = (level_at(img, x, y, 0) - level_at(img, x - 1, y, 0)).abs();
            if x % 8 == grid_x {
                edge.push(jump);
            } else {
                inside.push(jump);
            }
        }
    }
    let mean = |v: Vec<f64>| v.iter().sum::<f64>() / v.len() as f64;
    (mean(edge), mean(inside))
}

#[test]
fn block_edges_show_on_a_smooth_ramp_and_move_with_the_grid() {
    let across = levels(64, 32, 1, |x, _, _| 96.0 + x as f64);
    let (edge, inside) = column_jumps(&across, 0);
    assert!((edge - inside).abs() < 1e-3, "the ramp itself has no edges");
    for grid in [0u8, 3] {
        let out = jpeg_on_grid(&across, 10, Chroma::Full, grid, 0).image;
        let (edge, inside) = column_jumps(&out, grid.into());
        assert!(edge > inside + 1.0, "grid {grid}: {edge} against {inside}");
        // Looking on the wrong grid must not find them.
        let (edge, inside) = column_jumps(&out, (3 - grid).into());
        assert!(edge < inside, "grid {grid}: {edge} against {inside}");
    }
    // The same picture on its side: grid_y does for rows what grid_x does for columns.
    let turn = |img: &Image| {
        Image::from_fn(img.height, img.width, 1, Transfer::Srgb, |x, y, _| {
            img.get(y, x, 0)
        })
    };
    let out = jpeg_on_grid(&turn(&across), 10, Chroma::Full, 0, 3).image;
    let (edge, inside) = column_jumps(&turn(&out), 3);
    assert!(edge > inside + 1.0, "grid_y: {edge} against {inside}");
}

#[test]
fn grey_pictures_ignore_the_chroma_setting() {
    let grey = levels(24, 20, 3, |x, y, _| ((x * 29 + y * 53) % 256) as f64);
    let full = jpeg(&grey, 30, Chroma::Full).image;
    let half = jpeg(&grey, 30, Chroma::Half).image;
    assert_eq!(full, half);
    // Luma weights sum to 1, so one channel gives the same picture as three.
    let single = levels(24, 20, 1, |x, y, _| ((x * 29 + y * 53) % 256) as f64);
    let single = jpeg(&single, 30, Chroma::Full).image;
    for y in 0..20 {
        for x in 0..24 {
            for c in 0..3 {
                assert!((full.get(x, y, c) - single.get(x, y, 0)).abs() < 1e-5);
            }
        }
    }
}

// At quality 100 each flat plane is off by at most 1/16 (half a DC step of 1,
// divided by 8), so blue is off by at most (1 + 1.772) / 16 = 0.18 levels.
#[test]
fn colours_survive_quality_100() {
    let colour = [200.0, 90.0, 30.0];
    for chroma in [Chroma::Full, Chroma::Half] {
        let out = jpeg(&levels(16, 16, 3, |_, _, c| colour[c]), 100, chroma).image;
        for (c, want) in colour.iter().enumerate() {
            let got = level_at(&out, 5, 9, c);
            assert!((got - want).abs() < 0.2, "channel {c}: {got}");
        }
    }
}

// Columns alternate between Cr = 128 + 40 and 128 - 40 at constant Y and Cb.
// Averaging 2x2 cells leaves grey; full resolution keeps the stripes.
#[test]
fn only_420_averages_colour() {
    let swing = |x: usize| if x.is_multiple_of(2) { 40.0 } else { -40.0 };
    let stripes = levels(16, 16, 3, |x, _, c| {
        128.0 + swing(x) * [1.402, -0.714136, 0.0][c]
    });
    let red = |chroma| level_at(&jpeg(&stripes, 100, chroma).image, 4, 4, 0);
    assert!((red(Chroma::Half) - 128.0).abs() < 1.0);
    assert!((red(Chroma::Full) - (128.0 + 40.0 * 1.402)).abs() < 8.0);
}

#[test]
fn output_is_not_rounded_to_8_bits() {
    let img = levels(16, 16, 1, |x, y, _| ((x * 29 + y * 53) % 120) as f64 + 60.0);
    let out = jpeg(&img, 50, Chroma::Full).image;
    let whole = |v: &&f32| (**v * 255.0 - (**v * 255.0).round()).abs() < 1e-3;
    assert!(out.data.iter().filter(whole).count() < 32);
    assert!(out.data.iter().all(|v| (0.0..=1.0).contains(v)));
}
