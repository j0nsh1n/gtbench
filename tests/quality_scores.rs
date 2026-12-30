//! PSNR, SSIM and the heat colours against hand-computed values.

use gtbench::heatmap::colorize;
use gtbench::image::{Image, Transfer};
use gtbench::quality::{psnr_db, ssim};
use gtbench::rng::{derive_key, Site, Stream};

fn flat(level: f32, channels: usize) -> Image {
    Image::from_fn(32, 24, channels, Transfer::Srgb, |_, _, _| level)
}

fn textured() -> Image {
    Image::from_fn(32, 24, 3, Transfer::Srgb, |x, y, c| {
        0.1 + ((x * 7 + y * 13 + c * 5) % 17) as f32 / 20.0
    })
}

// -10 log10(0.0025) = 26.0206; 0.05 is off by 1e-9 in 32 bits.
#[test]
fn psnr_of_a_known_error() {
    for channels in [1, 3] {
        let db = psnr_db(&flat(0.55, channels), &flat(0.5, channels)).unwrap();
        assert!((db - 26.0206).abs() < 1e-4, "{db}");
    }
}

// An error on one channel of three only: mean square 0.01 / 3, so 20 + 4.7712 dB.
#[test]
fn psnr_pools_all_samples() {
    let one_channel_off = Image::from_fn(8, 8, 3, Transfer::Srgb, |_, _, c| [0.5, 0.6, 0.5][c]);
    let grey = Image::from_fn(8, 8, 3, Transfer::Srgb, |_, _, _| 0.5);
    let db = psnr_db(&one_channel_off, &grey).unwrap();
    assert!((db - 24.7712).abs() < 1e-4, "{db}");
}

#[test]
fn identical_pictures_have_no_error() {
    let img = textured();
    assert_eq!(psnr_db(&img, &img).unwrap(), f64::INFINITY);
    assert_eq!(ssim(&img, &img).unwrap(), 1.0);
}

// No variance in either picture, so only the brightness term is left:
// (2 * 0.55 * 0.5 + 0.0001) / (0.55^2 + 0.5^2 + 0.0001) = 0.5501 / 0.5526.
#[test]
fn ssim_of_a_brightness_shift() {
    for channels in [1, 3] {
        let s = ssim(&flat(0.55, channels), &flat(0.5, channels)).unwrap();
        assert!((s - 0.5501 / 0.5526).abs() < 1e-6, "{s}");
    }
}

// Black against black with one pixel at 0.5. A window that gives that pixel the
// weight w has mean 0.5 w and variance 0.25 (w - w^2); the black picture has mean,
// variance and covariance 0. The 11 x 11 windows that hold the pixel are not 1.
#[test]
fn ssim_window_is_a_gaussian_of_sigma_one_and_a_half() {
    let dot = Image::from_fn(32, 24, 1, Transfer::Srgb, |x, y, _| {
        if (x, y) == (16, 12) {
            0.5
        } else {
            0.0
        }
    });
    let bell = |k: i32| (-f64::from(k * k) / 4.5).exp();
    let total: f64 = (-5..=5).map(bell).sum();
    let mut sum = 32.0 * 24.0 - 121.0;
    for i in -5..=5 {
        for j in -5..=5 {
            let w = bell(i) * bell(j) / (total * total);
            sum += 0.0001 / (0.25 * w * w + 0.0001) * 0.0009 / (0.25 * (w - w * w) + 0.0009);
        }
    }
    let got = ssim(&dot, &flat(0.0, 1)).unwrap();
    assert!((got - sum / 768.0).abs() < 1e-9, "{got}");
}

/// SSIM of a flat 0.5 picture against itself plus noise of `sigma`.
fn ssim_of_noise(sigma: f64) -> f64 {
    let stream = Stream::new(derive_key(3, "quality-tests", 0, "noise"));
    let noisy = Image::from_fn(256, 256, 1, Transfer::Srgb, |x, y, _| {
        (0.5 + sigma * stream.normal(Site::new(x, y, 0, 0), 0)) as f32
    });
    let clean = Image::from_fn(256, 256, 1, Transfer::Srgb, |_, _, _| 0.5);
    ssim(&noisy, &clean).unwrap()
}

/// Reference variance and covariance are 0, so a window scores
/// `r(v) = C2 / (v + C2)`, `v` the variance it sees. The squared window weights
/// sum to `q = 1 / (4 pi 1.5^2)`. So `v` averages `sigma^2 (1 - q)` with a
/// relative variance of `2 q`, and the bend of `r` lifts its mean by the factor
/// `1 + (1 - r)^2 2 q`.
///
/// Limit: a window covers about `4 pi 1.5^2 = 28` pixels, so 256 x 256 pixels hold
/// about 2300 separate windows. Each has a relative spread of
/// `(1 - r) sqrt(2 q) = 0.19`: standard error 0.4 %, six of them 2.4 %. The higher
/// terms left out above are below 0.6 %.
fn check_noise_ssim(sigma: f64, got: f64) -> bool {
    let q = 1.0 / (4.0 * std::f64::consts::PI * 2.25);
    let r = 0.0009 / (sigma * sigma * (1.0 - q) + 0.0009);
    let want = r * (1.0 + (1.0 - r).powi(2) * 2.0 * q);
    (got / want - 1.0).abs() < 0.03
}

#[test]
fn ssim_of_noise_on_a_flat_picture() {
    let got = ssim_of_noise(0.05);
    assert!(check_noise_ssim(0.05, got), "{got}");
}

// 10 % more noise raises v by 21 %, from 0.00241 to 0.00292, and lowers r by 13 %.
#[test]
fn ssim_noise_limit_rejects_ten_percent_more_noise() {
    assert!(!check_noise_ssim(0.05, ssim_of_noise(0.055)));
}

#[test]
fn scores_refuse_pictures_that_cannot_be_compared() {
    let a = flat(0.5, 1);
    let other_shape = Image::new(31, 24, 1, Transfer::Srgb);
    let other_transfer = a.to_transfer(Transfer::Linear);
    let empty = Image::new(0, 0, 1, Transfer::Srgb);
    for (x, y) in [(&a, &other_shape), (&a, &other_transfer), (&empty, &empty)] {
        assert!(psnr_db(x, y).is_err());
        assert!(ssim(x, y).is_err());
    }
}

fn bytes(img: &Image, x: usize) -> [f64; 3] {
    [0, 1, 2].map(|c| f64::from(img.get(x, 0, c)) * 255.0)
}

fn close(got: [f64; 3], want: [f64; 3]) -> bool {
    got.iter().zip(want).all(|(g, w)| (g - w).abs() < 1e-3)
}

#[test]
fn heat_ends_on_the_first_and_last_anchor() {
    let values = [0.0, 0.2, 0.3, -0.2, 0.1];
    let row = Image::from_fn(5, 1, 1, Transfer::Linear, |x, _, _| values[x]);
    let heat = colorize(&row, f64::from(0.2f32));
    assert_eq!((heat.channels, heat.transfer), (3, Transfer::Srgb));
    assert!(close(bytes(&heat, 0), [0.0, 0.0, 4.0]));
    for x in 1..4 {
        assert!(close(bytes(&heat, x), [252.0, 255.0, 164.0]), "pixel {x}");
    }
    // Half way is 3.5 of 7 steps: the mean of (159, 42, 99) and (212, 72, 66).
    assert!(close(bytes(&heat, 4), [185.5, 57.0, 82.5]));
}

#[test]
fn an_all_zero_map_is_dark_at_its_own_maximum() {
    let heat = colorize(&Image::new(2, 1, 1, Transfer::Srgb), 0.0);
    assert!(close(bytes(&heat, 0), [0.0, 0.0, 4.0]));
}

#[test]
fn heat_never_gets_darker_as_the_value_rises() {
    let row = Image::from_fn(1001, 1, 1, Transfer::Srgb, |x, _, _| x as f32 / 1000.0);
    let luma = colorize(&row, 1.0).luma();
    for pair in luma.data.windows(2) {
        assert!(pair[1] > pair[0], "{} then {}", pair[0], pair[1]);
    }
}
