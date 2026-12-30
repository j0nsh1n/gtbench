//! The likeness of two pictures (SPEC.md section 8.1, rule 5). The hand-made grids are in
//! the module's own tests.

use gtbench::image::{Image, Transfer};
use gtbench::likeness::{likeness, Detail};

/// Grey blocks of 4 x 4 pixels with values that look random, between `lo` and `hi`.
fn blocks(width: usize, height: usize, salt: usize, lo: f32, hi: f32) -> Image {
    Image::from_fn(width, height, 3, Transfer::Linear, |x, y, _| {
        // The SplitMix64 finaliser: neighbouring block numbers give unrelated values.
        let mut n = (x / 4 + 57 * (y / 4) + salt) as u64;
        n = (n ^ (n >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        n = (n ^ (n >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        n ^= n >> 31;
        lo + (hi - lo) * (n % 101) as f32 / 100.0
    })
}

fn detail(picture: &Image) -> Detail {
    Detail::of(picture).expect("enough detail")
}

// sRGB is not linear, so other colours do not score exactly 1.
#[test]
fn other_colours_score_high() {
    let a = detail(&blocks(64, 48, 1, 0.1, 0.9));
    assert!((likeness(&a, &a) - 1.0).abs() < 1e-9);
    let faded = likeness(&a, &detail(&blocks(64, 48, 1, 0.3, 0.6)));
    assert!((0.7..1.0).contains(&faded), "{faded}");
    let negative = likeness(&a, &detail(&blocks(64, 48, 1, 0.9, 0.1)));
    assert!((0.7..1.0).contains(&negative), "{negative}");
}

// 0.869285 comes from a separate script that follows the formulas of SPEC 8.1. A blur of 1.5 or 2.5 in place
// of 2 gives 0.8742 or 0.8629.
#[test]
fn a_fixed_pair_scores_what_the_formulas_give() {
    let scene = |bar: f32| {
        Image::from_fn(64, 48, 1, Transfer::Srgb, |x, y, _| {
            let (dx, dy) = (x as i32 - 24, y as i32 - 24);
            if dx * dx + dy * dy < 144 {
                0.8
            } else if (48..54).contains(&x) {
                bar
            } else {
                0.2
            }
        })
    };
    let score = likeness(&detail(&scene(0.2)), &detail(&scene(0.5)));
    assert!((score - 0.869285).abs() < 1e-5, "{score}");
}

#[test]
fn unrelated_pictures_score_low() {
    let a = detail(&blocks(64, 48, 1, 0.1, 0.9));
    let b = detail(&blocks(64, 48, 9000, 0.1, 0.9));
    let score = likeness(&a, &b);
    assert!(score < 0.7, "{score}");
}

#[test]
fn a_flat_picture_has_no_detail() {
    let flat = Image::from_fn(32, 24, 3, Transfer::Linear, |_, _, _| 0.4);
    assert_eq!(Detail::of(&flat), None);
    let single = Image::from_fn(1, 1, 1, Transfer::Srgb, |_, _, _| 0.4);
    assert_eq!(Detail::of(&single), None);
}

// The small copy is one row of 64, on which the blur reaches 8 taps to each side. A period
// of 32 pixels is about 4 pixels of that copy.
#[test]
fn a_picture_one_pixel_high_is_compared() {
    let stripes = Image::from_fn(500, 1, 1, Transfer::Srgb, |x, _, _| {
        if x % 32 < 16 {
            0.1
        } else {
            0.9
        }
    });
    let a = detail(&stripes);
    assert!((likeness(&a, &a) - 1.0).abs() < 1e-9);
}
