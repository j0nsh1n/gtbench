//! The bilinear warp of SPEC.md section 5 against hand-computed blends.

use gtbench::image::{Image, Transfer};
use gtbench::temporal::{sample_bilinear, warp};
use gtbench::truth::Flow;

/// A 16 x 4 picture whose values follow no straight line, so that a wrong neighbour shows.
fn picture() -> Image {
    Image::from_fn(16, 4, 1, Transfer::Srgb, |x, y, _| {
        (x * x + 40 * y * y) as f32 / 1024.0
    })
}

fn constant_flow(dx: f32, dy: f32) -> Flow {
    let mut flow = Flow::new(16, 4);
    for y in 0..4 {
        for x in 0..16 {
            flow.set(x, y, dx, dy);
        }
    }
    flow
}

// Centre 10.5 minus 2.5 is 8.0, half way between the centres 7.5 and 8.5.
#[test]
fn two_and_a_half_pixels_blend_pixels_7_and_8() {
    let img = picture();
    let out = warp(&img, &constant_flow(-2.5, 0.0));
    let i = img.index(10, 1, 0);
    assert!(out.valid[i]);
    // (49 + 40 + 64 + 40) / 2 / 1024
    assert_eq!(out.image.data[i], 96.5 / 1024.0);
    assert_eq!(
        out.image.data[i],
        0.5 * img.get(7, 1, 0) + 0.5 * img.get(8, 1, 0)
    );
}

#[test]
fn zero_flow_is_the_identity() {
    let img = picture();
    let out = warp(&img, &Flow::new(16, 4));
    assert_eq!(out.image, img);
    assert!(out.valid.iter().all(|&v| v));
    assert!(out.weight_sq.iter().all(|&w| w == 1.0));
}

// The hull of centres runs from 0.5 to 15.5 and from 0.5 to 3.5.
#[test]
fn samples_outside_the_hull_are_invalid() {
    let img = picture();
    // -0.5 takes pixel 0 to 0.0, outside, and pixel 1 to 1.0, inside.
    let left = warp(&img, &constant_flow(-0.5, 0.0));
    let right = warp(&img, &constant_flow(0.5, 0.0));
    let up = warp(&img, &constant_flow(0.0, -1.0));
    let down = warp(&img, &constant_flow(0.0, 1.0));
    for y in 0..4 {
        for x in 0..16 {
            let i = y * 16 + x;
            assert_eq!(left.valid[i], x >= 1, "left at {x}, {y}");
            assert_eq!(right.valid[i], x <= 14, "right at {x}, {y}");
            assert_eq!(up.valid[i], y >= 1, "up at {x}, {y}");
            assert_eq!(down.valid[i], y <= 2, "down at {x}, {y}");
        }
    }
    assert_eq!((left.image.data[0], left.weight_sq[0]), (0.0, 0.0));
    let nowhere = warp(&img, &constant_flow(f32::NAN, 0.0));
    assert!(nowhere.valid.iter().all(|&v| !v));
}

// Whole pixel: 1^2. Half in one axis: 2 * 0.5^2. Half in both: 4 * 0.25^2.
#[test]
fn squared_weights_count_the_blended_pixels() {
    let img = picture();
    for (dx, dy, want) in [
        (-3.0, 0.0, 1.0),
        (-2.5, 0.0, 0.5),
        (0.0, -0.5, 0.5),
        (-0.5, -0.5, 0.25),
    ] {
        let out = warp(&img, &constant_flow(dx, dy));
        assert_eq!(out.weight_sq[img.index(8, 2, 0)], want, "flow {dx}, {dy}");
    }
}

#[test]
fn sample_uses_each_axis_weight_on_its_own_axis() {
    let img = picture();
    // (5.75, 1.75) is 0.25 past the centre of column 5 and of row 1.
    // Rows 1 and 2: 0.75 * 25 + 0.25 * 36 = 27.75, plus 40 and 160.
    // 0.75 * 67.75 + 0.25 * 187.75 = 97.75.
    assert_eq!(sample_bilinear(&img, 5.75, 1.75), Some(97.75 / 1024.0));
    // (5.75, 1.5) stays in row 1.
    assert_eq!(sample_bilinear(&img, 5.75, 1.5), Some(67.75 / 1024.0));
    assert_eq!(sample_bilinear(&img, 0.5, 0.5), Some(0.0));
    // The last centre: (225 + 360) / 1024.
    assert_eq!(sample_bilinear(&img, 15.5, 3.5), Some(585.0 / 1024.0));
    for (x, y) in [(0.49, 1.0), (15.51, 1.0), (3.0, 0.49), (3.0, 3.51)] {
        assert_eq!(sample_bilinear(&img, x, y), None, "at {x}, {y}");
    }
}
