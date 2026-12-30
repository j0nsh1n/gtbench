//! Fixed filters, their step response, and quantization.

use gtbench::filter::{
    convolve_separable, gaussian_taps, sinc_lowpass_taps, step_extremes, Window,
};
use gtbench::image::{Image, Transfer};
use gtbench::npy::{Npy, NpyData};
use gtbench::ops::{Applied, Op, OpCtx};
use gtbench::resample::Boundary;
use std::f64::consts::PI;

const CTX: OpCtx = OpCtx {
    seed: 1,
    item_id: "filter-tests",
    op_index: 0,
    frame: 0,
};

fn run(op: Op, img: &Image) -> Applied {
    op.apply(img, &CTX).unwrap()
}

fn grey(width: usize, height: usize, f: impl Fn(usize, usize) -> f64) -> Image {
    Image::from_fn(width, height, 1, Transfer::Srgb, |x, y, _| f(x, y) as f32)
}

fn truth(a: &Applied, field: &str) -> f64 {
    a.truth[field].as_f64().unwrap()
}

fn largest(img: &Image) -> f64 {
    img.data.iter().copied().fold(f32::MIN, f32::max).into()
}

/// Dark left half, white right half, wide enough that no filter here sees both
/// the edge and the border.
fn step_picture() -> Image {
    grey(80, 6, |x, _| if x < 40 { 0.0 } else { 1.0 })
}

// ---- taps ----

#[test]
fn gaussian_taps_are_symmetric_and_sum_to_one() {
    for (sigma, len) in [(0.5, 5), (1.0, 9), (1.3, 13), (4.0, 33)] {
        // 2 ceil(4 sigma) + 1 taps.
        let g = gaussian_taps(sigma);
        assert_eq!(g.len(), len, "sigma {sigma}");
        assert!((g.iter().sum::<f64>() - 1.0).abs() < 1e-14);
        assert!(g.iter().eq(g.iter().rev()));
        // Neighbouring taps at the centre differ by exp(-1 / (2 sigma^2)).
        let ratio = g[len / 2 + 1] / g[len / 2];
        assert!((ratio - libm::exp(-0.5 / (sigma * sigma))).abs() < 1e-14);
    }
}

#[test]
fn short_rect_sinc_matches_its_written_taps() {
    let taps = sinc_lowpass_taps(0.25, 3, Window::Rect);
    let side = -1.0 / (3.0 * PI);
    let raw = [side, 0.0, 1.0 / PI, 0.5, 1.0 / PI, 0.0, side];
    let sum = 0.5 + 4.0 / (3.0 * PI);
    assert_eq!(taps.len(), 7);
    for (t, r) in taps.iter().zip(raw) {
        assert!((t - r / sum).abs() < 1e-15);
    }
    let (over, under) = step_extremes(&taps);
    assert!((over - 0.114_779).abs() < 1e-6, "{over}");
    assert!((under - 0.114_779).abs() < 1e-6, "{under}");
}

#[test]
fn long_rect_sinc_rings_at_the_gibbs_value() {
    let (over, under) = step_extremes(&sinc_lowpass_taps(0.05, 256, Window::Rect));
    assert!((over - 0.0895).abs() < 0.002, "{over}");
    assert!((under - 0.0895).abs() < 0.002, "{under}");
}

// Reference values from an independent Python sum of the spec's formula.
#[test]
fn windows_order_by_overshoot() {
    let over = |window| step_extremes(&sinc_lowpass_taps(0.25, 4, window)).0;
    let (rect, lanczos, hann) = (
        over(Window::Rect),
        over(Window::Lanczos),
        over(Window::Hann),
    );
    assert!((rect - 0.11478).abs() < 1e-4, "{rect}");
    assert!((lanczos - 0.05416).abs() < 1e-4, "{lanczos}");
    assert!((hann - 0.03657).abs() < 1e-4, "{hann}");
    assert!(rect > lanczos && lanczos > hann);
}

#[test]
fn step_extremes_are_floored_at_zero() {
    assert_eq!(step_extremes(&[1.0]), (0.0, 0.0));
    assert_eq!(step_extremes(&[0.25, 0.5, 0.25]), (0.0, 0.0));
    // Sums -0.5, 1.5, 1.
    assert_eq!(step_extremes(&[-0.5, 2.0, -0.5]), (0.5, 0.5));
}

// ---- convolution ----

#[test]
fn convolution_uses_x_minus_k_and_the_boundary() {
    // Only the tap k = -1 is set, so every pixel reads x + 1 and y + 1.
    let img = grey(4, 3, |x, y| (y * 4 + x) as f64 / 16.0);
    let left = [1.0, 0.0, 0.0];
    let out = convolve_separable(&img, &left, Boundary::Reflect);
    assert_eq!(out.get(1, 1, 0), img.get(2, 2, 0));
    assert_eq!(out.get(3, 2, 0), img.get(3, 2, 0));
    let out = convolve_separable(&img, &left, Boundary::Wrap);
    assert_eq!(out.get(3, 2, 0), img.get(0, 0, 0));
}

#[test]
fn gaussian_blur_spreads_a_dot_into_the_product_of_its_taps() {
    let dot = grey(21, 21, |x, y| f64::from(u8::from(x == 10 && y == 10)));
    let a = run(Op::GaussianBlur { sigma: 1.0 }, &dot);
    let g = gaussian_taps(1.0);
    for y in 0..21 {
        for x in 0..21 {
            let tap = |p: usize| if (6..=14).contains(&p) { g[p - 6] } else { 0.0 };
            let got = f64::from(a.image.get(x, y, 0));
            assert!((got - tap(x) * tap(y)).abs() < 1e-8);
        }
    }
    let taps: Vec<f64> = serde_json::from_value(a.truth["taps"].clone()).unwrap();
    assert_eq!(taps, g);
    // A Gaussian never goes past the step it smooths.
    assert!(truth(&a, "step_overshoot") < 1e-14);
    assert_eq!(truth(&a, "step_undershoot"), 0.0);
}

#[test]
fn unsharp_overshoots_by_the_stated_amount() {
    // g[0] of sigma 1 is 0.398943, so the overshoot is 0.5 - g[0] / 2 = 0.300528.
    let op = Op::Unsharp {
        sigma: 1.0,
        amount: 1.0,
    };
    let a = run(op, &step_picture());
    let over = truth(&a, "step_overshoot");
    assert!((over - 0.300_528).abs() < 1e-6, "{over}");
    assert!((truth(&a, "step_undershoot") - over).abs() < 1e-12);
    assert!((largest(&a.image) - (1.0 + over)).abs() < 1e-4);
    let lowest = -largest(&a.image.map(|_, _, _, v| -v));
    assert!((lowest + over).abs() < 1e-4);

    let half = Op::Unsharp {
        sigma: 2.0,
        amount: 0.5,
    };
    let a = run(half, &step_picture());
    let want = 0.5 * (0.5 - gaussian_taps(2.0)[8] / 2.0);
    assert!((truth(&a, "step_overshoot") - want).abs() < 1e-12);
    assert!((largest(&a.image) - (1.0 + want)).abs() < 1e-4);
}

#[test]
fn sinc_lowpass_rings_on_a_real_edge_as_recorded() {
    let op = Op::SincLowpass {
        cutoff: 0.25,
        half_taps: 3,
        window: Window::Rect,
    };
    let a = run(op, &step_picture());
    assert!((truth(&a, "step_overshoot") - 0.114_779).abs() < 1e-6);
    assert!((largest(&a.image) - 1.114_779).abs() < 1e-4);
}

// ---- quantize ----

fn band_edges(a: &Applied) -> &[u8] {
    match &a.aux[0] {
        (
            name,
            Npy {
                data: NpyData::U8(v),
                ..
            },
        ) if name == "band_edges" => v,
        other => panic!("expected band_edges as |u1, got {other:?}"),
    }
}

#[test]
fn quantize_twice_changes_nothing() {
    let img = Image::from_fn(64, 64, 3, Transfer::Linear, |x, y, c| {
        ((x * 31 + y * 17 + c * 7) % 101) as f32 / 90.0 - 0.05
    });
    for bits in [1, 3, 8, 10, 16] {
        let once = run(Op::Quantize { bits }, &img).image;
        let twice = run(Op::Quantize { bits }, &once).image;
        assert_eq!(once, twice, "{bits} bits");
        assert!(once.data.iter().all(|v| (0.0..=1.0).contains(v)));
    }
}

#[test]
fn quantize_rounds_half_up_to_the_nearest_level() {
    // One bit: L = 1, so floor(x + 0.5).
    let img = grey(4, 1, |x, _| [0.49, 0.5, -3.0, 7.0][x]);
    let a = run(Op::Quantize { bits: 1 }, &img);
    assert_eq!(a.image.data, [0.0, 1.0, 0.0, 1.0]);
}

/// Relative error of the measured standard deviation against `step / sqrt(12)`.
fn uniform_error_mismatch(error: &[f64], step: f64) -> f64 {
    let n = error.len() as f64;
    let mean = error.iter().sum::<f64>() / n;
    let var = error.iter().map(|e| (e - mean).powi(2)).sum::<f64>() / n;
    (var.sqrt() / (step / 12f64.sqrt()) - 1.0).abs()
}

#[test]
fn quantize_error_of_a_fine_ramp_is_uniform() {
    let ramp = grey(6001, 1, |x, _| x as f64 / 6000.0);
    let a = run(Op::Quantize { bits: 4 }, &ramp);
    let pairs = a.image.data.iter().zip(&ramp.data);
    let error: Vec<f64> = pairs.map(|(y, x)| f64::from(*y) - f64::from(*x)).collect();
    let step = 1.0 / 15.0;
    assert!(uniform_error_mismatch(&error, step) < 0.05);
    assert_eq!(a.truth["levels"], 16);
    assert!((truth(&a, "step") - step).abs() < 1e-15);
    assert!((truth(&a, "uniform_error_sigma") - 0.019_245).abs() < 1e-6);
    // Errors 10 % too large must be refused.
    let larger: Vec<f64> = error.iter().map(|e| 1.1 * e).collect();
    assert!(uniform_error_mismatch(&larger, step) > 0.05);
}

#[test]
fn a_three_bit_ramp_has_seven_band_edges() {
    let ramp = grey(256, 4, |x, _| x as f64 / 255.0);
    let a = run(Op::Quantize { bits: 3 }, &ramp);
    let edges = band_edges(&a);
    let columns = (0..256).filter(|&x| (0..4).any(|y| edges[y * 256 + x] == 1));
    assert_eq!(columns.count(), 7);
    assert_eq!(edges.iter().filter(|&&e| e == 1).count(), 7 * 4);
}

#[test]
fn band_edges_look_right_and_down_in_every_channel() {
    // One blue sample differs: marked are the pixel, its left and its upper neighbour.
    let img = Image::from_fn(3, 3, 3, Transfer::Srgb, |x, y, c| {
        f32::from(u8::from((x, y, c) == (1, 1, 2)))
    });
    let a = run(Op::Quantize { bits: 8 }, &img);
    assert_eq!(band_edges(&a), [0, 1, 0, 1, 1, 0, 0, 0, 0]);
}
