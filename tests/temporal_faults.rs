//! Every fault of SPEC.md section 6 against the reading the spec promises.
//!
//! Statistical limits are 6 standard errors of the figure they guard, worked
//! out beside each check. `*_rejects_*` tests feed the same check a fault that
//! is wrong by a stated amount and need it to say no.

mod temporal_scene;

use gtbench::image::Image;
use gtbench::recipe::to_json;
use gtbench::sha256;
use gtbench::temporal::{inject, Injector, TemporalOptions, TemporalReport, SCORING_VERSION};
use gtbench::truth::{status, FrameTruth};
use temporal_scene::{at_rest, moving_disk, score, score_with, still, within, Disk, Scene, PIXELS};

const SEED: u64 = 0x5eed;

fn faulty(injector: Injector, reference: &[Image], truth: &[FrameTruth]) -> Vec<Image> {
    inject(&injector, reference, truth, SEED).unwrap()
}

fn read(scene: &Scene, injector: Injector) -> TemporalReport {
    let (reference, truth) = (scene.reference(), scene.truth());
    score(&faulty(injector, &reference, &truth), &reference, &truth)
}

#[test]
fn ideal_reads_zero_everywhere() {
    let r = read(&moving_disk(), Injector::Ideal);
    let zero = Some(0.0);
    assert_eq!(
        (r.error_rms, r.residual_rms, r.persistence),
        (zero, zero, None)
    );
    assert_eq!((r.shimmer_rms, r.flicker_rms), (zero, zero));
    assert_eq!(r.rhythm, vec![0.0; 5]);
    assert_eq!((r.ghost_weights, r.ghost_weight), (vec![0.0; 4], zero));
    assert!(r.age_curve.iter().flatten().all(|&e| e == 0.0));
    assert_eq!((r.psnr_db, r.ssim), (Some(f64::INFINITY), Some(1.0)));
}

/// Checks a still scene of 12 frames. With `N = 11 * 3072 = 33792` valid samples:
/// - error: relative standard error `1 / sqrt(2 N)` = 0.39 %, six are 2.4 %.
/// - residual `z_t - z_{t-1}`: neighbouring frames share a sample, so the sum of
///   the 11 squares has variance `(11 * 8 + 20 * 2) sigma^4` per pixel. The mean
///   square, `2 sigma^2`, then has a relative standard error of
///   `sqrt(128 / 3072) / 11 / 2` = 0.93 %, its root half of that, six are 2.8 %.
/// - persistence: `1 / sqrt(N)` = 0.0054, six are 0.033.
fn check_still_shimmer(r: &TemporalReport, sigma: f64) -> Result<(), String> {
    within("blend_q", r.blend_q, 1.0, 0.0)?;
    within("error", r.error_rms.unwrap(), sigma, 0.024 * sigma)?;
    let residual = 2f64.sqrt() * sigma;
    within(
        "residual",
        r.residual_rms.unwrap(),
        residual,
        0.028 * residual,
    )?;
    within("persistence", r.persistence.unwrap(), 0.0, 0.033)
}

#[test]
fn shimmer_on_a_still_scene() {
    let r = read(&still(), Injector::Shimmer { sigma: 0.03 });
    check_still_shimmer(&r, 0.03).unwrap();
}

#[test]
fn still_shimmer_limit_rejects_five_percent_more_noise() {
    let r = read(&still(), Injector::Shimmer { sigma: 0.0315 });
    assert!(check_still_shimmer(&r, 0.03).is_err());
}

// A tenth of the last frame's error carried over: persistence 0.1, limit 0.033.
#[test]
fn persistence_limit_rejects_a_tenth_of_carried_error() {
    let (reference, truth) = (still().reference(), still().truth());
    let noisy = faulty(Injector::Shimmer { sigma: 0.03 }, &reference, &truth);
    let mut carried = noisy.clone();
    for t in 1..noisy.len() {
        carried[t] = noisy[t].map(|x, y, c, v| {
            v + 0.1 * (noisy[t - 1].get(x, y, c) - reference[t - 1].get(x, y, c))
        });
    }
    let r = score(&carried, &reference, &truth);
    assert!(within("persistence", r.persistence.unwrap(), 0.0, 0.033).is_err());
}

/// The background moves half a pixel per frame along x, so the warp averages
/// two old samples: residual variance `sigma^2 (1 + 1/2)`. Its squares have
/// variance `2 * 1.5^2`, and share a sample with 2 neighbours in the row
/// (covariance 1/4) and 4 in the adjacent frames (1/2):
/// `4.5 + 2 * 2/16 + 4 * 2/4 = 6.75` per sample. With `N = 11 * 63 * 48 = 33264`
/// the mean square has a relative standard error of `sqrt(6.75 / N) / 1.5` =
/// 0.95 %, its root half of that, six are 2.9 %.
fn check_half_pixel_shimmer(r: &TemporalReport, sigma: f64) -> Result<(), String> {
    within("valid pixels", r.valid_pixels as f64, 33264.0, 0.0)?;
    within("blend_q", r.blend_q, 0.5, 0.0)?;
    let residual = 1.5f64.sqrt() * sigma;
    within(
        "residual",
        r.residual_rms.unwrap(),
        residual,
        0.029 * residual,
    )
}

fn half_pixel_pan() -> Scene {
    Scene {
        background: |t| (0.5 * t as f64, 0.0),
        ..still()
    }
}

#[test]
fn shimmer_under_a_half_pixel_pan() {
    let r = read(&half_pixel_pan(), Injector::Shimmer { sigma: 0.03 });
    check_half_pixel_shimmer(&r, 0.03).unwrap();
}

#[test]
fn half_pixel_limit_rejects_five_percent_more_noise() {
    let r = read(&half_pixel_pan(), Injector::Shimmer { sigma: 0.0315 });
    assert!(check_half_pixel_shimmer(&r, 0.03).is_err());
}

// Luma of independent noise on three channels: sigma * sqrt(0.2126^2 + 0.7152^2
// + 0.0722^2) = 0.7496 sigma. The limits do not depend on the size of sigma.
#[test]
fn shimmer_on_colour_frames_is_weighed_by_luma() {
    let colour = Scene {
        channels: 3,
        ..still()
    };
    let r = read(&colour, Injector::Shimmer { sigma: 0.04 });
    check_still_shimmer(&r, 0.7496 * 0.04).unwrap();
    assert!(check_still_shimmer(&r, 0.04).is_err());
}

#[test]
fn blur_is_an_error_that_stays() {
    let r = read(&still(), Injector::Blur { sigma: 1.2 });
    assert!(r.error_rms.unwrap() > 0.01, "{:?}", r.error_rms);
    assert!(r.persistence.unwrap() > 0.9, "{:?}", r.persistence);
    // The same frame blurred the same way every time: nothing changes.
    assert_eq!((r.residual_rms, r.shimmer_rms), (Some(0.0), Some(0.0)));
}

#[test]
fn flicker_is_twice_amplitude_times_mean() {
    let (reference, truth) = (still().reference(), still().truth());
    let amplitude = 0.02;
    let out = faulty(Injector::Flicker { amplitude }, &reference, &truth);
    let got = score(&out, &reference, &truth).flicker_rms.unwrap();
    let mean = reference[0].data.iter().map(|&v| f64::from(v)).sum::<f64>() / PIXELS;
    within("flicker", got, 2.0 * amplitude * mean, 1e-6).unwrap();
    // The sign starts at + on frame 0.
    let first = f64::from(out[0].get(5, 5, 0) / reference[0].get(5, 5, 0));
    within("gain of frame 0", first, 1.02, 1e-6).unwrap();
}

/// The accumulator gives `h_k = (1 - alpha) alpha^k`. Frames older than the 4
/// fitted lags carry `alpha^5 = 1/32` together. Where the disk's texture is
/// new at every lag, the best stand-in for an unrelated old frame is the mean of
/// the 5 frames the fit knows, which adds `1/32 / 5 = 0.006` to each lag; where
/// a pixel changed once, lag 4 takes it all. The limit is twice that share, and
/// lag 4 is only held between its own weight and its own plus all of the rest.
fn check_ghost(r: &TemporalReport, alpha: f64) -> Result<(), String> {
    let h = &r.ghost_weights;
    for k in 1..=3 {
        let want = (1.0 - alpha) * alpha.powi(k);
        within(&format!("h_{k}"), h[k as usize - 1], want, 0.0125)?;
    }
    let last = (1.0 - alpha) * alpha.powi(4);
    let rest = alpha.powi(5);
    within("h_4", h[3], last + rest / 2.0, rest / 2.0 + 0.0125)?;
    within(
        "ghost_weight",
        r.ghost_weight.unwrap(),
        h.iter().sum(),
        1e-12,
    )
}

#[test]
fn ghost_weights_follow_the_accumulator() {
    let r = read(&moving_disk(), Injector::Ghost { alpha: 0.5 });
    check_ghost(&r, 0.5).unwrap();
}

// alpha 0.55 moves h_2 and h_3 by 0.011 and 0.012 and raises the
// older rest to 0.050, 0.010 per lag, where the limit is 0.0125 in all.
#[test]
fn ghost_limit_rejects_a_tenth_more_history() {
    let r = read(&moving_disk(), Injector::Ghost { alpha: 0.55 });
    assert!(check_ghost(&r, 0.5).is_err());
}

/// Noise of 0.01 on a disk of about 380 pixels over 7 frames, 2660 samples. The
/// texture blends its grid values 1/4 to 3/4, so its variance is
/// `0.7^2 / 12 * (5/8)^2 = 0.016`, and every lag has at least
/// that much of its own, so a weight has a standard error of at most
/// `0.01 / sqrt(2660 * 0.016)` = 0.0015, six are 0.009.
fn check_no_ghost(r: &TemporalReport) -> Result<(), String> {
    for (k, &h) in r.ghost_weights.iter().enumerate() {
        within(&format!("h_{}", k + 1), h, 0.0, 0.009)?;
    }
    Ok(())
}

#[test]
fn shimmer_has_no_ghost_weights() {
    let r = read(&moving_disk(), Injector::Shimmer { sigma: 0.01 });
    assert_eq!(r.ghost_weights.len(), 4);
    check_no_ghost(&r).unwrap();
}

// alpha 0.02 puts 0.98 * 0.02 = 0.0196 on the first lag.
#[test]
fn no_ghost_limit_rejects_two_percent_of_history() {
    let r = read(&moving_disk(), Injector::Ghost { alpha: 0.02 });
    assert!(check_no_ghost(&r).is_err());
}

/// How many pixels have age `a` and appeared after the first frame.
fn count_age(truth: &[FrameTruth], a: usize) -> f64 {
    let later = truth.iter().skip(a + 1).flat_map(|t| &t.age);
    later.filter(|&&age| usize::from(age) == a).count() as f64
}

/// `E(a) = sigma decay^a`; over `n` pixels its relative standard error is `1 / sqrt(2 n)`.
fn check_age_curve(
    r: &TemporalReport,
    truth: &[FrameTruth],
    sigma: f64,
    decay: f64,
) -> Result<(), String> {
    let mut present = 0;
    for (a, e) in r.age_curve.iter().enumerate() {
        let n = count_age(truth, a);
        let Some(e) = *e else {
            within(&format!("pixels of the missing age {a}"), n, 0.0, 0.0)?;
            continue;
        };
        let want = sigma * decay.powi(a as i32);
        within(&format!("E({a})"), e, want, 6.0 * want / (2.0 * n).sqrt())?;
        present += 1;
    }
    // The first pixels to appear do so in frame 1 of 12, and reach age 10.
    within("ages present", f64::from(present), 11.0, 0.0)
}

fn read_fresh(decay: f64) -> (TemporalReport, Vec<FrameTruth>) {
    let scene = moving_disk();
    let fault = Injector::FreshPixelNoise { sigma: 0.05, decay };
    (read(&scene, fault), scene.truth())
}

#[test]
fn fresh_pixel_noise_fades_with_age() {
    let (r, truth) = read_fresh(0.6);
    check_age_curve(&r, &truth, 0.05, 0.6).unwrap();
    // No pixel can be older than 11 frames here, so nothing is settled.
    assert_eq!(
        (r.steady_error, r.fresh_penalty, r.frames_to_recover),
        (None, None, None)
    );
}

// 0.66 for 0.6: at age 3 the error is 1.1^3 = 1.33 times what it should be.
#[test]
fn age_curve_limit_rejects_a_tenth_slower_fading() {
    let (r, truth) = read_fresh(0.66);
    assert!(check_age_curve(&r, &truth, 0.05, 0.6).is_err());
}

/// Fresh noise `s` that fades by 1/4 per frame over a floor of 0.004, 24 frames.
fn read_recovery(s: f64) -> TemporalReport {
    let scene = Scene {
        frames: 24,
        disk: Some(Disk {
            radius: 11.0,
            centre: |t| (12.0 + 2.0 * t as f64, 24.0),
        }),
        ..still()
    };
    let (reference, truth) = (scene.reference(), scene.truth());
    let fresh = Injector::FreshPixelNoise {
        sigma: s,
        decay: 0.25,
    };
    let floor = Injector::Shimmer { sigma: 0.004 };
    let out = faulty(floor, &faulty(fresh, &reference, &truth), &truth);
    let opt = TemporalOptions {
        max_age: 12,
        ..TemporalOptions::default()
    };
    score_with(&out, &reference, &truth, &opt)
}

/// Independent errors add in squares: `E(0) = sqrt(0.0512^2 + 0.004^2) = 0.05136`,
/// 12.84 times the floor. `E(2) = sqrt(0.0032^2 + 0.004^2)` is 1.28 floors, not
/// yet recovered; `E(3) = sqrt(0.0008^2 + 0.004^2)` is 1.02, recovered at 3.
/// About 1000 pixels have age 0: six standard errors are `6 / sqrt(2000)` = 13 %.
/// More than 25000 are older than 12 frames: 6 / sqrt(50000) = 2.7 %.
fn check_recovery(r: &TemporalReport) -> Result<(), String> {
    within("steady", r.steady_error.unwrap(), 0.004, 0.027 * 0.004)?;
    within("penalty", r.fresh_penalty.unwrap(), 12.84, 0.14 * 12.84)?;
    within(
        "recovered at",
        r.frames_to_recover.unwrap() as f64,
        3.0,
        0.0,
    )
}

#[test]
fn recovery_penalty_and_time() {
    check_recovery(&read_recovery(0.0512)).unwrap();
}

#[test]
fn recovery_limit_rejects_a_third_more_fresh_noise() {
    let err = check_recovery(&read_recovery(0.0683)).unwrap_err();
    assert!(err.starts_with("penalty"), "{err}");
}

/// Mean squared error where `pick(status, age)` is true.
fn mean_square(
    out: &[Image],
    reference: &[Image],
    truth: &[FrameTruth],
    pick: impl Fn(u8, u8) -> bool,
) -> f64 {
    let (mut sum, mut n) = (0.0, 0u32);
    for ((o, r), t) in out.iter().zip(reference).zip(truth) {
        for i in 0..o.data.len() {
            if pick(t.status[i], t.age[i]) {
                sum += f64::from(o.data[i] - r.data[i]).powi(2);
                n += 1;
            }
        }
    }
    assert!(n > 100, "only {n} pixels to judge");
    sum / f64::from(n)
}

/// How much larger the squared error is on disoccluded pixels than on settled ones.
fn disocclusion_ratio(injector: Injector) -> f64 {
    let (reference, truth) = (moving_disk().reference(), moving_disk().truth());
    let out = faulty(injector, &reference, &truth);
    let on = |pick: fn(u8, u8) -> bool| mean_square(&out, &reference, &truth, pick);
    on(|s, _| s == status::DISOCCLUDED) / on(|_, age| age > 3)
}

// All motion is by whole pixels, so good history equals the reference and only
// wrong history is an error. It halves with every frame: at age 4 and above its
// square is at most 1/4^4 of the first, far below the factor of 5 asked here.
#[test]
fn stale_history_shows_on_disoccluded_pixels() {
    let ratio = disocclusion_ratio(Injector::StaleHistory { alpha: 0.5 });
    assert!(ratio > 5.0, "{ratio}");
}

#[test]
fn disocclusion_ratio_is_flat_for_an_even_fault() {
    let ratio = disocclusion_ratio(Injector::Shimmer { sigma: 0.03 });
    assert!(ratio < 1.5, "{ratio}");
}

#[test]
fn accumulators_match_hand_computed_frames() {
    // Flat frames 0, 1, 1 with alpha 0.25: 0, then 0.75, then 0.75 + 0.25 * 0.75.
    let truth = still().truth()[..3].to_vec();
    let reference: Vec<Image> = [0.0, 1.0, 1.0]
        .map(|v| still().paint(0, |_, _, _| v))
        .to_vec();
    for injector in [
        Injector::Ghost { alpha: 0.25 },
        Injector::StaleHistory { alpha: 0.25 },
    ] {
        let out = faulty(injector, &reference, &truth);
        assert_eq!(
            out.iter().map(|o| o.get(9, 9, 0)).collect::<Vec<_>>(),
            [0.0, 0.75, 0.9375]
        );
    }
}

// Background moving right by 1: column 0 comes from outside and has no sample.
#[test]
fn stale_history_follows_the_motion_and_skips_missing_samples() {
    let pan = Scene {
        background: |t| (t as f64, 0.0),
        channels: 3,
        ..still()
    };
    let (reference, truth) = (pan.reference(), pan.truth());
    let out = faulty(Injector::StaleHistory { alpha: 0.5 }, &reference, &truth);
    let ghost = faulty(Injector::Ghost { alpha: 0.5 }, &reference, &truth);
    let worst = |frames: &[Image]| {
        let pairs = frames.iter().zip(&reference);
        pairs
            .flat_map(|(a, b)| a.data.iter().zip(&b.data))
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()))
    };
    assert!(worst(&out) < 1e-6, "{}", worst(&out));
    assert!(worst(&ghost) > 0.1);
}

#[test]
fn the_seed_decides_every_bit() {
    let scene = Scene {
        background: at_rest,
        channels: 3,
        frames: 3,
        ..moving_disk()
    };
    let (reference, truth) = (scene.reference(), scene.truth());
    for injector in [
        Injector::Shimmer { sigma: 0.02 },
        Injector::FreshPixelNoise {
            sigma: 0.02,
            decay: 0.5,
        },
    ] {
        let run = |seed| inject(&injector, &reference, &truth, seed).unwrap();
        assert_eq!(run(1), run(1));
        for (a, b) in run(1).iter().zip(&run(2)) {
            assert_ne!(a.sample_hash(), b.sample_hash());
        }
        // New noise on every frame and channel, not one pattern repeated.
        let noise = |t: usize, c: usize| run(1)[t].get(40, 20, c) - reference[t].get(40, 20, c);
        assert_ne!(noise(1, 0), noise(2, 0));
        assert_ne!(noise(1, 0), noise(1, 1));
    }
}

#[test]
fn injectors_are_spelled_as_in_the_spec() {
    let parse = |text: &str| serde_json::from_str::<Injector>(text);
    assert_eq!(parse(r#"{"kind":"ideal"}"#).unwrap(), Injector::Ideal);
    assert_eq!(
        parse(r#"{"kind":"stale_history","alpha":0.5}"#).unwrap(),
        Injector::StaleHistory { alpha: 0.5 }
    );
    assert_eq!(
        parse(r#"{"kind":"fresh_pixel_noise","sigma":0.05,"decay":0.6}"#).unwrap(),
        Injector::FreshPixelNoise {
            sigma: 0.05,
            decay: 0.6
        }
    );
    assert!(parse(r#"{"kind":"blur","sigma":1,"amount":2}"#).is_err());
    assert!(parse(r#"{"kind":"ideal","sigma":1}"#).is_err());
}

#[test]
fn impossible_faults_are_refused() {
    let (reference, truth) = (still().reference(), still().truth());
    for injector in [
        Injector::Blur { sigma: 0.0 },
        Injector::Flicker {
            amplitude: f64::NAN,
        },
        Injector::Shimmer { sigma: -0.1 },
        Injector::Ghost { alpha: 1.5 },
        Injector::StaleHistory { alpha: -0.1 },
        Injector::FreshPixelNoise {
            sigma: 0.1,
            decay: 1.5,
        },
    ] {
        assert!(
            inject(&injector, &reference, &truth, 0).is_err(),
            "{injector:?}"
        );
    }
    assert!(inject(&Injector::Ideal, &reference, &truth[1..], 0).is_err());
}

// Stored scores are only as good as the rules that made them. If this fails after a wanted
// change to a figure: raise SCORING_VERSION, make the stored scores again, then update both here.
#[test]
fn a_changed_figure_needs_a_new_scoring_version() {
    let scene = moving_disk();
    let (reference, truth) = (scene.reference(), scene.truth());
    let blurred = faulty(Injector::Blur { sigma: 1.0 }, &reference, &truth);
    let output = faulty(Injector::Shimmer { sigma: 0.01 }, &blurred, &truth);
    let opt = TemporalOptions {
        max_age: 4,
        ..TemporalOptions::default()
    };
    let report = score_with(&output, &reference, &truth, &opt);
    let every_figure = serde_json::to_value(&report).unwrap();
    assert!(every_figure
        .as_object()
        .unwrap()
        .values()
        .all(|v| !v.is_null()));
    assert_eq!(
        (
            SCORING_VERSION,
            sha256::hex(to_json(&report).unwrap().as_bytes()).as_str()
        ),
        (
            "gtbench.scoring/1",
            "a2ae49c3b96d415d40f69c9689cdca7775cccd814a34f773714f9337ca038139"
        )
    );
}
