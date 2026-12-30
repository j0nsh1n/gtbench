//! Resampling kernels, taps, boundaries and the resize operator.

use gtbench::image::{Image, Transfer};
use gtbench::kernel::Kernel;
use gtbench::ops::{Op, OpCtx};
use gtbench::resample::{axis_weights, resize, Boundary};

const CTX: OpCtx = OpCtx {
    seed: 1,
    item_id: "resize-tests",
    op_index: 0,
    frame: 0,
};

const KERNELS: [Kernel; 7] = [
    Kernel::Box,
    Kernel::Triangle,
    Kernel::Cubic { a: -0.5 },
    Kernel::Cubic { a: -0.75 },
    Kernel::Mitchell,
    Kernel::Lanczos { lobes: 2 },
    Kernel::Lanczos { lobes: 3 },
];

const BOUNDARIES: [Boundary; 3] = [Boundary::Clamp, Boundary::Reflect, Boundary::Wrap];

/// A picture whose samples all differ, at values 32-bit floats hold exactly.
fn numbered(width: usize, height: usize, channels: usize) -> Image {
    Image::from_fn(width, height, channels, Transfer::Linear, |x, y, c| {
        ((y * width + x) * channels + c) as f32 / 1024.0
    })
}

fn plain(img: &Image, kernel: &Kernel, w: usize, h: usize, antialias: bool, phase: f64) -> Image {
    resize(
        img,
        kernel,
        w,
        h,
        antialias,
        phase,
        phase,
        Boundary::Reflect,
    )
}

#[test]
fn a_constant_picture_stays_constant() {
    let flat = Image::from_fn(13, 9, 3, Transfer::Linear, |_, _, c| [0.3, 0.6, 1.7][c]);
    for kernel in &KERNELS {
        for antialias in [false, true] {
            for boundary in BOUNDARIES {
                for (w, h, phase) in [(5, 4, 0.0), (31, 20, 0.0), (13, 3, 0.3), (1, 1, -2.5)] {
                    let out = resize(&flat, kernel, w, h, antialias, phase, phase, boundary);
                    assert_eq!((out.width, out.height), (w, h));
                    for px in out.data.chunks(3) {
                        // Weights sum to 1 within 1e-15, far below 32-bit rounding.
                        assert_eq!(px, [0.3, 0.6, 1.7], "{kernel:?} {antialias} {boundary:?}");
                    }
                }
            }
        }
    }
}

#[test]
fn box_with_antialias_at_two_is_the_mean_of_four() {
    let img = numbered(8, 6, 3);
    let out = plain(&img, &Kernel::Box, 4, 3, true, 0.0);
    for y in 0..3 {
        for x in 0..4 {
            for c in 0..3 {
                let at = |dx, dy| img.get(2 * x + dx, 2 * y + dy, c);
                let mean = (at(0, 0) + at(1, 0) + at(0, 1) + at(1, 1)) / 4.0;
                assert_eq!(out.get(x, y, c), mean);
            }
        }
    }
}

#[test]
fn box_without_antialias_picks_single_pixels() {
    let img = numbered(8, 6, 1);
    for (phase, offset) in [(0.0, 0), (0.5, 1)] {
        let out = plain(&img, &Kernel::Box, 4, 3, false, phase);
        for y in 0..3 {
            for x in 0..4 {
                let picked = img.get(2 * x + offset, 2 * y + offset, 0);
                assert_eq!(out.get(x, y, 0), picked, "phase {phase}");
            }
        }
    }
    // Different factors per axis must not be swapped: 4 across, 2 down.
    // Position (i + 0.5) * 4 = 4i + 2, whose left pixel is 4i + 1.
    let out = plain(&img, &Kernel::Box, 2, 3, false, 0.0);
    assert_eq!(out.get(1, 2, 0), img.get(5, 4, 0));
    // An odd factor lands on a pixel centre: (i + 0.5) * 3 = 3i + 1.5 is pixel 3i + 1.
    let img = numbered(9, 6, 1);
    let out = plain(&img, &Kernel::Box, 3, 2, false, 0.0);
    for y in 0..2 {
        for x in 0..3 {
            assert_eq!(out.get(x, y, 0), img.get(3 * x + 1, 3 * y + 1, 0));
        }
    }
}

#[test]
fn catmull_rom_weights_between_two_pixels() {
    // Same size, phase 0.5: sample 4 sits at 5.0, midway between pixels 4 and 5.
    let taps = &axis_weights(
        &Kernel::Cubic { a: -0.5 },
        12,
        12,
        true,
        0.5,
        Boundary::Clamp,
    )[4];
    let expected = [(3, -0.0625), (4, 0.5625), (5, 0.5625), (6, -0.0625)];
    assert_eq!(taps.len(), 4);
    for (got, want) in taps.iter().zip(expected) {
        assert_eq!(got.0, want.0);
        assert!((got.1 - want.1).abs() < 1e-15, "{got:?}");
    }
}

#[test]
fn kernel_values() {
    // sinc(1/2) = 2 / pi and sinc(1/6) = sin(pi/6) / (pi/6) = 3 / pi.
    let lanczos = Kernel::Lanczos { lobes: 3 };
    assert!((lanczos.eval(0.5) - 0.607_927).abs() < 1e-6);
    // B = C = 1/3: k(0) = (6 - 2/3) / 6 = 8/9 and k(1) = B / 6 = 1/18.
    assert!((Kernel::Mitchell.eval(0.0) - 8.0 / 9.0).abs() < 1e-15);
    assert!((Kernel::Mitchell.eval(1.0) - 1.0 / 18.0).abs() < 1e-14);
    // a|t|^3 - 5a|t|^2 + 8a|t| - 4a at 1.5 is a (3.375 - 11.25 + 12 - 4) = a / 8.
    assert!((Kernel::Cubic { a: -0.75 }.eval(1.5) + 0.75 / 8.0).abs() < 1e-15);
    assert_eq!(Kernel::Triangle.eval(-0.25), 0.75);
    assert_eq!((Kernel::Box.eval(-0.5), Kernel::Box.eval(0.5)), (1.0, 0.0));
    for kernel in &KERNELS {
        assert_eq!(kernel.eval(kernel.radius() + 1e-9), 0.0);
        assert_eq!(kernel.eval(-kernel.radius() - 1e-9), 0.0);
    }
}

#[test]
fn same_size_is_the_identity_except_for_mitchell() {
    let img = numbered(9, 7, 3);
    let largest_change = |kernel: &Kernel| {
        let out = plain(&img, kernel, 9, 7, true, 0.0);
        let pairs = out.data.iter().zip(&img.data);
        pairs.map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)
    };
    for kernel in &KERNELS {
        match kernel {
            // sin(pi k) is about 1e-16 in 64-bit arithmetic, not 0.
            Kernel::Lanczos { .. } => assert!(largest_change(kernel) < 1e-7),
            Kernel::Mitchell => assert!(largest_change(kernel) > 1e-4),
            _ => assert_eq!(largest_change(kernel), 0.0, "{kernel:?}"),
        }
    }
}

#[test]
fn upscaling_reproduces_a_ramp() {
    // Value 0.1 + 0.02 c at coordinate c, so pixel x holds 0.1 + 0.02 (x + 0.5).
    let ramp = |c: f64| 0.1 + 0.02 * c;
    let img = Image::from_fn(16, 16, 1, Transfer::Linear, |x, _, _| {
        ramp(x as f64 + 0.5) as f32
    });
    for kernel in [Kernel::Triangle, Kernel::Cubic { a: -0.5 }] {
        let out = plain(&img, &kernel, 40, 16, true, 0.0);
        // The widest kernel reaches 2 input pixels, 5 output pixels.
        for x in 5..35 {
            let want = ramp((x as f64 + 0.5) * 0.4);
            assert!((f64::from(out.get(x, 8, 0)) - want).abs() < 1e-7);
        }
    }
}

/// Point sampling at `phase` picks input index `i + phase` for whole phases.
fn picked(n: usize, phase: f64, boundary: Boundary) -> Vec<usize> {
    axis_weights(&Kernel::Box, n, n, false, phase, boundary)
        .iter()
        .map(|taps| {
            assert_eq!(taps.len(), 1);
            assert_eq!(taps[0].1, 1.0);
            taps[0].0
        })
        .collect()
}

#[test]
fn boundaries_fold_outside_taps() {
    // Indices -2, -1, 0, 1.
    assert_eq!(picked(4, -2.0, Boundary::Clamp), [0, 0, 0, 1]);
    assert_eq!(picked(4, -2.0, Boundary::Reflect), [1, 0, 0, 1]);
    assert_eq!(picked(4, -2.0, Boundary::Wrap), [2, 3, 0, 1]);
    // Indices 3, 4, 5, 6.
    assert_eq!(picked(4, 3.0, Boundary::Clamp), [3, 3, 3, 3]);
    assert_eq!(picked(4, 3.0, Boundary::Reflect), [3, 3, 2, 1]);
    assert_eq!(picked(4, 3.0, Boundary::Wrap), [3, 0, 1, 2]);
    // Indices -6 to -3: past the far edge the mirror image repeats.
    assert_eq!(picked(4, -6.0, Boundary::Reflect), [2, 3, 3, 2]);
}

#[test]
fn weights_on_the_same_index_add_and_sum_to_one() {
    for kernel in &KERNELS {
        let only = axis_weights(kernel, 1, 3, true, 0.0, Boundary::Reflect);
        for taps in only {
            assert_eq!(taps.len(), 1);
            assert!((taps[0].1 - 1.0).abs() < 1e-14);
        }
        for taps in axis_weights(kernel, 10, 7, true, 0.2, Boundary::Reflect) {
            let sum: f64 = taps.iter().map(|t| t.1).sum();
            assert!((sum - 1.0).abs() < 1e-14);
            assert!(taps.windows(2).all(|w| w[0].0 < w[1].0));
        }
    }
}

#[test]
fn resize_truth_reports_the_geometry() {
    let truth = |antialias: bool| {
        let op = Op::Resize {
            kernel: Kernel::Lanczos { lobes: 3 },
            out_width: 4,
            out_height: 24,
            antialias,
            phase_x: 0.0,
            phase_y: 0.0,
            boundary: Boundary::Reflect,
        };
        op.apply(&numbered(16, 12, 1), &CTX).unwrap().truth
    };
    let t = truth(true);
    // 16 -> 4 is a scale of 4, 12 -> 24 one of 0.5. The kernel spans 2 * 3 * stretch.
    assert_eq!((&t["scale_x"], &t["scale_y"]), (&4.0.into(), &0.5.into()));
    assert_eq!(
        (&t["stretch_x"], &t["stretch_y"]),
        (&4.0.into(), &1.0.into())
    );
    assert_eq!((&t["taps_x"], &t["taps_y"]), (&24.into(), &6.into()));
    let t = truth(false);
    assert_eq!((&t["stretch_x"], &t["taps_x"]), (&1.0.into(), &6.into()));
}

// Scale 1.5 with a box 1.5 wide: positions 0.75, 2.25, ... cover [0, 1.5) and
// [1.5, 3). Pixel centres 0.5 and then 1.5, 2.5 fall inside: 1 tap, then 2.
#[test]
fn a_fractional_scale_reports_its_largest_tap_count() {
    let op = Op::Resize {
        kernel: Kernel::Box,
        out_width: 2,
        out_height: 1,
        antialias: true,
        phase_x: 0.0,
        phase_y: 0.0,
        boundary: Boundary::Reflect,
    };
    let img = numbered(3, 1, 1);
    let taps = axis_weights(&Kernel::Box, 3, 2, true, 0.0, Boundary::Reflect);
    assert_eq!([taps[0].len(), taps[1].len()], [1, 2]);
    assert_eq!(op.apply(&img, &CTX).unwrap().truth["taps_x"], 2);
}
