//! Noise operators against the statistics SPEC.md states for them.
//!
//! Every limit is 6 standard errors of the estimate it guards, so a correct
//! generator essentially never fails. `*_limit_rejects_*` tests feed the same
//! check data that is wrong by a stated amount and need it to say no.

use gtbench::image::{Image, Transfer};
use gtbench::npy::NpyData;
use gtbench::ops::{Applied, ImpulseKind, Op, OpCtx};
use gtbench::rng::{derive_key, Site, Stream};

const CTX: OpCtx = OpCtx {
    seed: 0x5eed,
    item_id: "noise-tests",
    op_index: 2,
    frame: 5,
};

/// Samples in a 512x512 grey picture.
const N: f64 = 262_144.0;

fn flat(level: f32) -> Image {
    Image::from_fn(512, 512, 1, Transfer::Linear, |_, _, _| level)
}

fn run(op: Op, img: &Image) -> Applied {
    op.apply(img, &CTX).unwrap()
}

/// `y - x` for every sample.
fn residual(y: &Image, x: &Image) -> Vec<f64> {
    let pairs = y.data.iter().zip(&x.data);
    pairs.map(|(a, b)| f64::from(*a) - f64::from(*b)).collect()
}

fn mean_and_variance(v: &[f64]) -> (f64, f64) {
    let n = v.len() as f64;
    let mean = v.iter().sum::<f64>() / n;
    let var = v.iter().map(|a| (a - mean).powi(2)).sum::<f64>() / n;
    (mean, var)
}

fn within(what: &str, got: f64, want: f64, limit: f64) -> Result<(), String> {
    if (got - want).abs() <= limit {
        Ok(())
    } else {
        Err(format!("{what} {got}, expected {want} +- {limit}"))
    }
}

fn truth(a: &Applied, field: &str) -> f64 {
    a.truth[field].as_f64().unwrap()
}

fn mask(a: &Applied) -> &[u8] {
    let (name, array) = &a.aux[0];
    assert_eq!(name, "impulse_mask");
    match &array.data {
        NpyData::U8(v) => v,
        other => panic!("mask is not |u1: {other:?}"),
    }
}

// ---- gaussian_noise ----

/// For n independent normal samples the mean has standard error sigma / sqrt(n)
/// and the standard deviation sigma / sqrt(2 n).
fn check_normal(residual: &[f64], sigma: f64) -> Result<(), String> {
    let n = residual.len() as f64;
    let (mean, var) = mean_and_variance(residual);
    within("mean", mean, 0.0, 6.0 * sigma / n.sqrt())?;
    let limit = 6.0 * sigma / (2.0 * n).sqrt();
    within("standard deviation", var.sqrt(), sigma, limit)
}

#[test]
fn gaussian_noise_has_the_stated_sigma() {
    // Not clipped: a level of 0 must give symmetric noise too.
    for level in [0.0, 0.5] {
        let x = flat(level);
        let a = run(Op::GaussianNoise { sigma: 0.05 }, &x);
        check_normal(&residual(&a.image, &x), 0.05).unwrap();
    }
}

#[test]
fn gaussian_limit_rejects_five_percent_more_sigma_and_a_small_offset() {
    let x = flat(0.5);
    let a = run(Op::GaussianNoise { sigma: 1.05 * 0.05 }, &x);
    let wrong_sigma = check_normal(&residual(&a.image, &x), 0.05).unwrap_err();
    assert!(wrong_sigma.starts_with("standard deviation"));

    // 0.001 is 2 % of sigma; the limit on the mean is 6 * 0.05 / 512 = 0.0006.
    let good = run(Op::GaussianNoise { sigma: 0.05 }, &x);
    let shifted: Vec<f64> = residual(&good.image, &x).iter().map(|r| r + 1e-3).collect();
    assert!(check_normal(&shifted, 0.05)
        .unwrap_err()
        .starts_with("mean"));
}

#[test]
fn gaussian_noise_follows_the_written_formula_and_key() {
    let x = Image::from_fn(7, 5, 3, Transfer::Srgb, |x, y, c| {
        (x + 2 * y + c) as f32 / 20.0
    });
    let a = run(Op::GaussianNoise { sigma: 0.1 }, &x);
    let stream = Stream::new(derive_key(0x5eed, "noise-tests", 2, "noise"));
    assert_eq!(a.keys, [("noise".to_string(), stream.key_hex())]);
    let expected = x.map(|px, py, c, v| {
        (f64::from(v) + 0.1 * stream.normal(Site::new(px, py, 5, c), 0)) as f32
    });
    assert_eq!(a.image, expected);
}

#[test]
fn gaussian_truth() {
    let a = run(Op::GaussianNoise { sigma: 0.1 }, &flat(0.5));
    assert_eq!(truth(&a, "sigma"), 0.1);
    assert!((truth(&a, "variance") - 0.01).abs() < 1e-15);
    assert!((truth(&a, "sigma_8bit") - 25.5).abs() < 1e-12);
    // -20 log10(0.1) = 20.
    assert!((truth(&a, "expected_psnr_db") - 20.0).abs() < 1e-12);
}

// ---- poisson_noise and poisson_gaussian_noise ----

/// Mean x and variance V = x / peak + read_sigma^2. The sample variance has
/// standard error sqrt((k4 + 2 V^2) / n), where the fourth cumulant k4 of a
/// Poisson count divided by peak is x / peak^3 and that of read noise is 0.
fn check_shot(y: &Image, x: f64, peak: f64, read_sigma: f64) -> Result<(), String> {
    let samples: Vec<f64> = y.data.iter().map(|&v| f64::from(v)).collect();
    let (mean, var) = mean_and_variance(&samples);
    let want = x / peak + read_sigma * read_sigma;
    within("mean", mean, x, 6.0 * (want / N).sqrt())?;
    let k4 = x / peak.powi(3);
    let limit = 6.0 * ((k4 + 2.0 * want * want) / N).sqrt();
    within("variance", var, want, limit)
}

/// At peak 100 these are mean counts of 3, 20 and 80: both Poisson methods.
const LEVELS: [f32; 3] = [0.03, 0.2, 0.8];

#[test]
fn poisson_noise_has_the_stated_mean_and_variance() {
    for level in LEVELS {
        let a = run(Op::PoissonNoise { peak: 100.0 }, &flat(level));
        check_shot(&a.image, level.into(), 100.0, 0.0).unwrap();
        assert_eq!(truth(&a, "peak"), 100.0);
        assert_eq!(truth(&a, "gain_a"), 0.01);
        assert_eq!(truth(&a, "offset_b"), 0.0);
    }
}

#[test]
fn poisson_gaussian_noise_adds_the_read_variance() {
    let op = Op::PoissonGaussianNoise {
        peak: 100.0,
        read_sigma: 0.03,
    };
    for level in LEVELS {
        let a = run(op.clone(), &flat(level));
        check_shot(&a.image, level.into(), 100.0, 0.03).unwrap();
        assert!((truth(&a, "offset_b") - 0.0009).abs() < 1e-15);
        let purposes: Vec<&str> = a.keys.iter().map(|(p, _)| p.as_str()).collect();
        assert_eq!(purposes, ["shot", "read"]);
    }
}

#[test]
fn shot_limits_reject_a_wrong_peak_a_wrong_level_and_missing_read_noise() {
    // Peak 95 instead of 100 raises the variance by 5.3 %; the limit is near 1.7 %.
    let a = run(Op::PoissonNoise { peak: 95.0 }, &flat(0.8));
    let e = check_shot(&a.image, f64::from(0.8f32), 100.0, 0.0).unwrap_err();
    assert!(e.starts_with("variance"), "{e}");
    // A level 2 % too bright: 0.016 off, the limit is 6 * sqrt(0.008 / N) = 0.001.
    let a = run(Op::PoissonNoise { peak: 100.0 }, &flat(0.816));
    let e = check_shot(&a.image, 0.8, 100.0, 0.0).unwrap_err();
    assert!(e.starts_with("mean"), "{e}");
    // Read noise left out: at level 0.03 it is three quarters of the variance.
    let a = run(Op::PoissonNoise { peak: 100.0 }, &flat(0.03));
    let e = check_shot(&a.image, f64::from(0.03f32), 100.0, 0.03).unwrap_err();
    assert!(e.starts_with("variance"), "{e}");
}

#[test]
fn negative_light_counts_as_none() {
    let below = flat(-0.3);
    let a = run(Op::PoissonNoise { peak: 100.0 }, &below);
    assert!(a.image.data.iter().all(|&v| v == 0.0));
    let op = Op::PoissonGaussianNoise {
        peak: 100.0,
        read_sigma: 0.03,
    };
    check_shot(&run(op, &below).image, 0.0, 100.0, 0.03).unwrap();
}

// ---- impulse_noise ----

fn impulse(p: f64, kind: ImpulseKind, salt_fraction: f64, per_channel: bool) -> Op {
    Op::ImpulseNoise {
        p,
        kind,
        salt_fraction,
        per_channel,
    }
}

/// A share q of n trials has standard error sqrt(q (1 - q) / n).
fn check_share(what: &str, hits: usize, n: f64, q: f64) -> Result<(), String> {
    let limit = 6.0 * (q * (1.0 - q) / n).sqrt();
    within(what, hits as f64 / n, q, limit)
}

fn salt_and_replaced(img: &Image) -> (usize, usize) {
    let count = |v: f32| img.data.iter().filter(|&&s| s == v).count();
    (count(1.0), count(1.0) + count(0.0))
}

#[test]
fn salt_and_pepper_shares() {
    let op = impulse(0.1, ImpulseKind::SaltPepper, 0.3, false);
    let a = run(op, &flat(0.5));
    let (salt, replaced) = salt_and_replaced(&a.image);
    check_share("replaced share", replaced, N, 0.1).unwrap();
    check_share("salt share", salt, replaced as f64, 0.3).unwrap();
    assert_eq!(truth(&a, "p"), 0.1);
    assert_eq!(a.truth["replaced_count"], replaced);
    assert_eq!(truth(&a, "replaced_fraction"), replaced as f64 / N);
}

#[test]
fn share_limits_reject_p_and_salt_fraction_that_are_off() {
    // Limits: 6 * sqrt(0.09 / N) = 0.0035 on p, 6 * sqrt(0.21 / 28800) = 0.016 on salt.
    let op = impulse(0.11, ImpulseKind::SaltPepper, 0.35, false);
    let (salt, replaced) = salt_and_replaced(&run(op, &flat(0.5)).image);
    assert!(check_share("replaced share", replaced, N, 0.1).is_err());
    assert!(check_share("salt share", salt, replaced as f64, 0.3).is_err());
}

#[test]
fn impulse_mask_marks_exactly_the_changed_pixels() {
    let grey = Image::from_fn(96, 64, 3, Transfer::Srgb, |_, _, _| 0.5);
    for kind in [ImpulseKind::SaltPepper, ImpulseKind::RandomValue] {
        for per_channel in [false, true] {
            let a = run(impulse(0.2, kind, 0.5, per_channel), &grey);
            let changed: Vec<u8> = a
                .image
                .data
                .chunks(3)
                .map(|px| u8::from(px.iter().any(|&v| v != 0.5)))
                .collect();
            assert_eq!(mask(&a), changed);
            assert_eq!(a.aux[0].1.shape, [64, 96]);
            let mixed = a.image.data.chunks(3).any(|p| p[0] != p[1] || p[1] != p[2]);
            assert_eq!(mixed, per_channel, "{kind:?}");
        }
    }
}

#[test]
fn per_channel_impulses_decide_for_every_sample() {
    let grey = Image::from_fn(512, 512, 3, Transfer::Srgb, |_, _, _| 0.5);
    let a = run(impulse(0.1, ImpulseKind::SaltPepper, 0.5, true), &grey);
    let (_, replaced) = salt_and_replaced(&a.image);
    check_share("replaced share", replaced, 3.0 * N, 0.1).unwrap();
    assert_eq!(a.truth["replaced_count"], replaced);
    // A pixel stays clean when all three samples do: 1 - 0.9^3 = 0.271.
    let marked = mask(&a).iter().filter(|&&m| m == 1).count();
    check_share("marked pixels", marked, N, 0.271).unwrap();
}

/// Uniform values in (0, 1): mean 1/2, variance 1/12, fourth central moment
/// 1/80, so the sample variance has standard error sqrt((1/80 - 1/144) / n).
fn check_uniform(v: &[f64]) -> Result<(), String> {
    let n = v.len() as f64;
    let (mean, var) = mean_and_variance(v);
    within("mean", mean, 0.5, 6.0 * (1.0 / 12.0 / n).sqrt())?;
    let limit = 6.0 * ((1.0 / 80.0 - 1.0 / 144.0) / n).sqrt();
    within("variance", var, 1.0 / 12.0, limit)
}

#[test]
fn random_value_impulses_are_uniform() {
    // p = 1 replaces every pixel.
    let a = run(
        impulse(1.0, ImpulseKind::RandomValue, 0.5, false),
        &flat(0.5),
    );
    let v: Vec<f64> = a.image.data.iter().map(|&v| f64::from(v)).collect();
    assert!(v.iter().all(|v| (0.0..=1.0).contains(v)));
    check_uniform(&v).unwrap();
    // Values squeezed 5 % towards the middle have 9.75 % less variance.
    let squeezed: Vec<f64> = v.iter().map(|v| 0.5 + 0.95 * (v - 0.5)).collect();
    assert!(check_uniform(&squeezed).is_err());
    // Values 1 % too high: 0.005 off, the limit is 6 * 0.2887 / 512 = 0.0034.
    let shifted: Vec<f64> = v.iter().map(|v| 1.01 * v).collect();
    assert!(check_uniform(&shifted).unwrap_err().starts_with("mean"));
}

// ---- correlated_gaussian_noise ----

fn correlated(sigma: f64, blur_sigma: f64) -> Op {
    Op::CorrelatedGaussianNoise { sigma, blur_sigma }
}

/// Neighbours of noise blurred with sigma b correlate as exp(-d^2 / (4 b^2)).
/// The number of independent samples falls by the sum of squared correlations,
/// b sqrt(2 pi) per axis.
fn independent_samples(n: f64, b: f64, axes: i32) -> f64 {
    n / (b * (2.0 * std::f64::consts::PI).sqrt()).powi(axes)
}

fn check_correlated_sigma(v: &[f64], sigma: f64, independent: f64) -> Result<(), String> {
    let (_, var) = mean_and_variance(v);
    let limit = 6.0 * sigma / (2.0 * independent).sqrt();
    within("standard deviation", var.sqrt(), sigma, limit)
}

#[test]
fn correlated_noise_keeps_sigma_inside_and_at_the_borders() {
    let independent = independent_samples(N, 1.0, 2);
    let x = flat(0.5);
    let a = run(correlated(0.05, 1.0), &x);
    check_correlated_sigma(&residual(&a.image, &x), 0.05, independent).unwrap();
    let a = run(correlated(1.05 * 0.05, 1.0), &x);
    assert!(check_correlated_sigma(&residual(&a.image, &x), 0.05, independent).is_err());

    // A tall picture for many border samples: 2 columns, 8192 rows, 3 channels.
    let tall = Image::from_fn(16, 8192, 3, Transfer::Linear, |_, _, _| 0.5);
    let border = |sigma: f64| -> Vec<f64> {
        let a = run(correlated(sigma, 1.0), &tall);
        residual(&a.image, &tall)
            .chunks(3)
            .enumerate()
            .filter(|(i, _)| i % 16 == 0 || i % 16 == 15)
            .flat_map(|(_, px)| px.to_vec())
            .collect()
    };
    let independent = independent_samples(2.0 * 8192.0 * 3.0, 1.0, 1);
    check_correlated_sigma(&border(0.05), 0.05, independent).unwrap();
    assert!(check_correlated_sigma(&border(1.05 * 0.05), 0.05, independent).is_err());
}

fn lag_one(field: &[f64], width: usize) -> f64 {
    let square: f64 = field.iter().map(|v| v * v).sum::<f64>() / field.len() as f64;
    let products: Vec<f64> = field
        .chunks(width)
        .flat_map(|row| row.windows(2).map(|w| w[0] * w[1]))
        .collect();
    products.iter().sum::<f64>() / products.len() as f64 / square
}

#[test]
fn correlated_noise_has_the_stated_correlation() {
    let x = flat(0.5);
    let a = run(correlated(0.05, 1.0), &x);
    let rho: Vec<f64> = serde_json::from_value(a.truth["autocorrelation"].clone()).unwrap();
    // R = ceil(4 * 1) = 4. Filter windows overlap up to 2 R = 8 pixels apart, so lags 0 to 8.
    assert_eq!(rho.len(), 9);
    assert!(
        rho[8] > 0.0,
        "the last listed lag still overlaps by one tap"
    );
    assert_eq!(rho[0], 1.0);
    for (d, r) in rho.iter().enumerate() {
        let continuous = libm::exp(-((d * d) as f64) / 4.0);
        assert!((r - continuous).abs() < 1e-3, "lag {d}: {r}");
    }

    // A correlation from m independent samples has standard error below 1 / sqrt(m).
    let limit = 6.0 / independent_samples(N, 1.0, 2).sqrt();
    let measured = lag_one(&residual(&a.image, &x), 512);
    within("lag 1", measured, rho[1], limit).unwrap();
    // Blur 1.2 instead of 1 gives exp(-1 / 5.76) = 0.841 instead of 0.779.
    let b = run(correlated(0.05, 1.2), &x);
    let measured = lag_one(&residual(&b.image, &x), 512);
    assert!(within("lag 1", measured, rho[1], limit).is_err());
}

// The double sum of the spec, at corners where taps reach outside the picture
// and coordinates wrap to 2^32 - k.
#[test]
fn correlated_noise_matches_the_double_sum() {
    let x = Image::from_fn(6, 5, 1, Transfer::Linear, |_, _, _| 0.25);
    let a = run(correlated(0.1, 0.7), &x);
    let stream = Stream::new(derive_key(0x5eed, "noise-tests", 2, "noise"));
    // R = ceil(2.8) = 3.
    let raw: Vec<f64> = (-3..=3)
        .map(|k| libm::exp(-f64::from(k * k) / (2.0 * 0.7 * 0.7)))
        .collect();
    let g: Vec<f64> = raw.iter().map(|v| v / raw.iter().sum::<f64>()).collect();
    let g2: f64 = g.iter().map(|v| v * v).sum();
    for (px, py) in [(0i64, 0i64), (5, 4), (2, 3)] {
        let mut f = 0.0;
        for (ga, a) in g.iter().zip(-3i64..) {
            for (gb, b) in g.iter().zip(-3i64..) {
                let site = Site {
                    x: (px - a).rem_euclid(1 << 32) as u32,
                    y: (py - b).rem_euclid(1 << 32) as u32,
                    frame: 5,
                    channel: 0,
                };
                f += ga * gb * stream.normal(site, 0);
            }
        }
        let got = f64::from(a.image.get(px as usize, py as usize, 0));
        assert!((got - (0.25 + 0.1 * f / g2)).abs() < 1e-7, "at {px}, {py}");
    }
}

// ---- sigma_ramp_noise ----

/// Each of 64 columns has 4096 samples: standard error sigma / sqrt(8192),
/// so the limit is 6.6 % of sigma.
fn check_ramp(y: &Image, x: &Image, left: f64, right: f64) -> Result<(), String> {
    let r = residual(y, x);
    for col in 0..64 {
        let sigma = left + (right - left) * (col as f64 + 0.5) / 64.0;
        let column: Vec<f64> = r.iter().skip(col).step_by(64).copied().collect();
        check_normal(&column, sigma).map_err(|e| format!("column {col}: {e}"))?;
    }
    Ok(())
}

#[test]
fn sigma_ramp_follows_its_formula() {
    let x = Image::from_fn(64, 4096, 1, Transfer::Srgb, |_, _, _| 0.5);
    let ramp = |sigma_left, sigma_right| Op::SigmaRampNoise {
        sigma_left,
        sigma_right,
    };
    let a = run(ramp(0.02, 0.1), &x);
    check_ramp(&a.image, &x, 0.02, 0.1).unwrap();
    assert_eq!(truth(&a, "sigma_left"), 0.02);
    assert_eq!(truth(&a, "sigma_right"), 0.1);

    let (name, map) = &a.aux[0];
    assert_eq!(
        (name.as_str(), &map.shape[..]),
        ("sigma_map", &[4096, 64][..])
    );
    let NpyData::F32(map) = &map.data else {
        panic!("sigma_map is not <f4")
    };
    for (i, &s) in map.iter().enumerate() {
        let want = 0.02 + 0.08 * ((i % 64) as f64 + 0.5) / 64.0;
        assert!((f64::from(s) - want).abs() < 1e-8);
    }

    // 10 % too much noise everywhere, and a ramp running the wrong way.
    let a = run(ramp(0.022, 0.11), &x);
    assert!(check_ramp(&a.image, &x, 0.02, 0.1).is_err());
    let a = run(ramp(0.1, 0.02), &x);
    assert!(check_ramp(&a.image, &x, 0.02, 0.1).is_err());
}
