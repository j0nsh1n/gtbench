//! The measures of SPEC.md section 5 on errors whose scores can be worked out by hand.

mod dataset_fixture;
mod temporal_scene;

use dataset_fixture::{sequence, written};
use gtbench::harness::LoadedSequence;
use gtbench::image::{Image, Transfer};
use gtbench::temporal::{
    evaluate, inject, Injector, Sequence, TemporalMaps, TemporalOptions, TemporalReport,
};
use gtbench::truth::{status, FrameTruth};
use serde_json::{json, Value};
use temporal_scene::{
    moving_disk, score, score_with, still, texture, within, Disk, Scene, HEIGHT, WIDTH,
};

/// 0.03125 is a power of two, so adding it to 0.5 is exact in 32 bits.
const STEP: f64 = 0.03125;

/// The frames of a still scene of value 0.5 plus `error(t)` everywhere.
fn uniform_error(error: impl Fn(usize) -> f64) -> TemporalReport {
    let scene = still();
    let reference = vec![scene.paint(0, |_, _, _| 0.5); scene.frames];
    let output: Vec<Image> = (0..scene.frames)
        .map(|t| scene.paint(t, |_, _, _| 0.5 + error(t)))
        .collect();
    score(&output, &reference, &scene.truth())
}

fn alternating(t: usize) -> f64 {
    if t.is_multiple_of(2) {
        STEP
    } else {
        -STEP
    }
}

fn check_rhythm(r: &TemporalReport, want: [f64; 5]) -> Result<(), String> {
    within("bins", r.rhythm.len() as f64, 5.0, 0.0)?;
    for (j, (&got, want)) in r.rhythm.iter().zip(want).enumerate() {
        within(&format!("P_{j}"), got, want, 1e-12)?;
    }
    Ok(())
}

// Every term of the sum for j = 4 is +a or every one -a: |8a|^2 / 64 = a^2.
#[test]
fn an_alternating_error_fills_the_last_bin() {
    let r = uniform_error(alternating);
    check_rhythm(&r, [0.0, 0.0, 0.0, 0.0, STEP * STEP]).unwrap();
    // It flips by 2a each frame, and strays from its mean of 0 by a.
    assert_eq!(
        (r.error_rms, r.residual_rms),
        (Some(STEP), Some(2.0 * STEP))
    );
    within("persistence", r.persistence.unwrap(), -1.0, 1e-12).unwrap();
    within("shimmer", r.shimmer_rms.unwrap(), STEP, 1e-12).unwrap();
    within("flicker", r.flicker_rms.unwrap(), 2.0 * STEP, 1e-12).unwrap();
}

#[test]
fn a_constant_error_fills_bin_zero() {
    let r = uniform_error(|_| STEP);
    check_rhythm(&r, [STEP * STEP, 0.0, 0.0, 0.0, 0.0]).unwrap();
    assert_eq!(
        (r.residual_rms, r.shimmer_rms, r.flicker_rms),
        (Some(0.0), Some(0.0), Some(0.0))
    );
    within("persistence", r.persistence.unwrap(), 1.0, 1e-12).unwrap();
    // -10 log10(0.03125^2) = 20 log10(32).
    within("psnr", r.psnr_db.unwrap(), 30.1030, 1e-4).unwrap();
}

// Frame 0 equals its reference and every later frame is off by a: the mean
// squared error over all T frames is a^2 (T - 1) / T. A mean of per-frame
// values would be infinite because of frame 0.
#[test]
fn psnr_pools_the_error_of_all_frames() {
    let frames = still().frames as f64;
    let r = uniform_error(|t| if t == 0 { 0.0 } else { STEP });
    let want = -10.0 * (STEP * STEP * (frames - 1.0) / frames).log10();
    within("psnr", r.psnr_db.unwrap(), want, 1e-9).unwrap();
}

// The two phases of a 4-frame cycle, +a +a -a -a: sum for j = 2 of 8 is
// a (1 - i + 1 - i) per half window, |4a (1 - i)|^2 / 64 = a^2 / 2. The other
// half sits at the mirrored j = 6, which is not reported.
#[test]
fn a_four_frame_cycle_fills_the_middle_bin() {
    let r = uniform_error(|t| if t % 4 < 2 { STEP } else { -STEP });
    check_rhythm(&r, [0.0, 0.0, STEP * STEP / 2.0, 0.0, 0.0]).unwrap();
}

/// Fresh noise of `sigma`: every bin averages `sigma^2 / 8`. Bins 0 and 4 are
/// squares of one normal number per pixel, relative standard error
/// `sqrt(2 / 3072)` = 2.6 %; the others of two, 1.8 %. Six are 15.3 % and 10.8 %.
/// The spread about the mean is `sigma sqrt(7/8)`, 7 free numbers per pixel:
/// `6 / sqrt(2 * 7 * 3072)` = 2.9 %.
fn check_noise_rhythm(r: &TemporalReport, sigma: f64) -> Result<(), String> {
    let want = sigma * sigma / 8.0;
    for (j, &p) in r.rhythm.iter().enumerate() {
        let limit = if j == 0 || j == 4 { 0.153 } else { 0.108 };
        within(&format!("P_{j}"), p, want, limit * want)?;
    }
    let spread = sigma * 0.875f64.sqrt();
    within("shimmer", r.shimmer_rms.unwrap(), spread, 0.029 * spread)
}

fn read_noise(sigma: f64) -> TemporalReport {
    let (reference, truth) = (still().reference(), still().truth());
    let out = inject(&Injector::Shimmer { sigma }, &reference, &truth, 5).unwrap();
    score(&out, &reference, &truth)
}

#[test]
fn fresh_noise_spreads_over_all_bins() {
    let r = read_noise(0.03);
    assert_eq!(r.rhythm.len(), 5);
    check_noise_rhythm(&r, 0.03).unwrap();
}

// 10 % more noise is 21 % more power.
#[test]
fn noise_rhythm_limit_rejects_ten_percent_more_noise() {
    let r = read_noise(0.033);
    assert!(check_noise_rhythm(&r, 0.03).is_err());
    let bins_only = TemporalReport {
        shimmer_rms: Some(0.03 * 0.875f64.sqrt()),
        ..r
    };
    assert!(check_noise_rhythm(&bins_only, 0.03).is_err());
}

/// Background and disk both move, by a different number of whole pixels each frame.
fn uneven_motion() -> Scene {
    Scene {
        background: |t| ((t + t / 2) as f64, (t / 3) as f64),
        disk: Some(Disk {
            radius: 11.0,
            centre: |t| (44.0 - (2 * t + t / 3) as f64, 20.0 + t as f64),
        }),
        ..still()
    }
}

/// The report for an error of 0.2 times a texture, painted per layer and local point by `error`.
fn read_painted(
    scene: &Scene,
    error: impl Fn(usize, u8, (f64, f64)) -> f64,
) -> (TemporalReport, TemporalMaps) {
    let output: Vec<Image> = (0..scene.frames)
        .map(|t| scene.paint(t, |layer, u, _| 0.5 + 0.2 * error(t, layer, u)))
        .collect();
    let reference = vec![scene.paint(0, |_, _, _| 0.5); scene.frames];
    let truth = scene.truth();
    let seq = Sequence {
        output: &output,
        reference: Some(&reference),
        truth: &truth,
    };
    evaluate(&seq, &TemporalOptions::default()).unwrap()
}

// An error glued to the surfaces is constant along every path, however the
// path bends. Following the wrong flow, frame or status would pick up other values.
#[test]
fn an_error_that_rides_along_does_not_shimmer() {
    let (r, maps) = read_painted(&uneven_motion(), |_, layer, u| {
        texture(20 + u32::from(layer), u)
    });
    let limit = 1e-6;
    within("residual", r.residual_rms.unwrap(), 0.0, limit).unwrap();
    within("shimmer", r.shimmer_rms.unwrap(), 0.0, limit).unwrap();
    within("persistence", r.persistence.unwrap(), 1.0, limit).unwrap();
    assert!(r.rhythm[0] > 0.005, "{:?}", r.rhythm);
    assert!(r.rhythm[1..].iter().all(|&p| p < 1e-12), "{:?}", r.rhythm);
    assert!(maps.shimmer.unwrap().map.data.iter().all(|&v| v < 1e-6));
}

#[test]
fn an_error_fixed_to_the_screen_shimmers_under_motion() {
    let scene = uneven_motion();
    let (r, _) = read_painted(&scene, |t, layer, u| {
        if layer != 0 {
            return 0.0;
        }
        // The screen's corner in local coordinates turns the point back into a screen position.
        let (_, corner) = scene.local((0.0, 0.0), t);
        texture(20, (u.0 - corner.0, u.1 - corner.1))
    });
    assert!(r.shimmer_rms.unwrap() > 0.02, "{:?}", r.shimmer_rms);
}

// The error sits only on pixels without usable history, in the last frame, so
// no valid pixel sees it now or as the past of a later frame.
#[test]
fn pixels_without_history_stay_out_of_the_sums() {
    let scene = moving_disk();
    let (reference, truth) = (scene.reference(), scene.truth());
    let mut output = reference.clone();
    let last = output.len() - 1;
    let mut hit = 0;
    for (v, &s) in output[last].data.iter_mut().zip(&truth[last].status) {
        if s != status::VALID {
            *v += 1.0;
            hit += 1;
        }
    }
    assert!(hit > 30, "{hit}");
    let r = score(&output, &reference, &truth);
    assert_eq!((r.error_rms, r.residual_rms), (Some(0.0), Some(0.0)));
    assert!(r.age_curve[0].unwrap() > 0.1, "{:?}", r.age_curve[0]);
}

// A pixel of age t in frame t has been visible since the first frame. An error there is
// the start of the sequence and must not hide how fast uncovered pixels recover.
#[test]
fn the_start_of_a_sequence_is_not_a_recovery() {
    let scene = moving_disk();
    let (reference, truth) = (scene.reference(), scene.truth());
    let with_error = |hit: fn(usize, usize) -> bool| {
        let mut output = reference.clone();
        for (t, (frame, truth)) in output.iter_mut().zip(&truth).enumerate() {
            for (v, &age) in frame.data.iter_mut().zip(&truth.age) {
                if hit(usize::from(age), t) {
                    *v += 0.5;
                }
            }
        }
        score(&output, &reference, &truth).age_curve
    };
    let start = with_error(|age, t| (1..4).contains(&age) && age == t);
    assert_eq!(start[..4], [Some(0.0); 4]);
    let recovery = with_error(|age, t| (1..4).contains(&age) && age < t);
    assert_eq!(recovery[0], Some(0.0));
    for e in &recovery[1..4] {
        assert!((e.unwrap() - 0.5).abs() < 1e-6, "{recovery:?}");
    }
}

// Output 0.5, 0.75, 0.5, ... on a still scene changes by 0.25 every frame.
#[test]
fn without_a_reference_only_the_warp_error_is_scored() {
    let scene = still();
    let output: Vec<Image> = (0..scene.frames)
        .map(|t| scene.paint(t, |_, _, _| if t % 2 == 0 { 0.5 } else { 0.75 }))
        .collect();
    let truth = scene.truth();
    let seq = Sequence {
        output: &output,
        reference: None,
        truth: &truth,
    };
    let (r, maps) = evaluate(&seq, &TemporalOptions::default()).unwrap();
    assert_eq!((r.warp_rms, r.blend_q), (0.25, 1.0));
    assert_eq!((r.frames, r.valid_pixels), (12, 11 * 3072));
    assert_eq!((r.uncovered_pixels, r.ghost_separation), (0, None));
    assert_eq!(
        (r.error_rms, r.residual_rms, r.persistence),
        (None, None, None)
    );
    assert_eq!(
        (r.shimmer_rms, r.ghost_weight, r.steady_error),
        (None, None, None)
    );
    assert_eq!((r.flicker_rms, r.psnr_db, r.ssim), (None, None, None));
    assert!(r.rhythm.is_empty() && r.ghost_weights.is_empty() && r.age_curve.is_empty());
    assert!(maps.error.is_empty() && maps.residual.is_empty() && maps.shimmer.is_none());
}

#[test]
fn maps_hold_the_signed_error_of_each_frame() {
    let (r, maps) = read_painted(&still(), |t, _, _| t as f64);
    assert_eq!(
        (maps.error.len(), maps.residual.len()),
        (r.frames, r.frames)
    );
    within(
        "error of frame 3",
        maps.error[3].get(4, 5, 0).into(),
        0.6,
        1e-6,
    )
    .unwrap();
    within(
        "residual of frame 3",
        maps.residual[3].get(4, 5, 0).into(),
        0.2,
        1e-6,
    )
    .unwrap();
    assert!(maps.residual[0].data.iter().all(|&v| v == 0.0));
}

#[test]
fn too_few_frames_skip_only_what_needs_more() {
    let (reference, truth) = (moving_disk().reference(), moving_disk().truth());
    // Seven frames are one short of the window; five give the fit of 4 lags no frame.
    let seven = score(&reference[..7], &reference[..7], &truth[..7]);
    assert_eq!((seven.shimmer_rms, seven.rhythm), (None, vec![]));
    assert_eq!(seven.ghost_weights.len(), 4);
    let five = score(&reference[..5], &reference[..5], &truth[..5]);
    assert_eq!((five.ghost_weight, five.ghost_weights), (None, vec![]));
    assert_eq!(five.ghost_separation, Some(0.0));
    assert_eq!(five.residual_rms, Some(0.0));
}

// A lag count the sequence cannot serve gives no fit, however large it is.
#[test]
fn more_ghost_lags_than_frames_give_no_fit() {
    let (reference, truth) = (moving_disk().reference(), moving_disk().truth());
    for ghost_lags in [reference.len(), usize::MAX] {
        let options = TemporalOptions {
            ghost_lags,
            ..TemporalOptions::default()
        };
        let r = score_with(&reference, &reference, &truth, &options);
        assert_eq!((r.ghost_weight, r.ghost_weights), (None, vec![]));
        assert_eq!(r.ghost_separation, Some(0.0));
    }
}

// The window is frames 4 to 11; an error that ends with frame 3 is before it.
#[test]
fn the_window_is_the_last_eight_frames() {
    let r = uniform_error(|t| if t < 4 { STEP } else { 0.0 });
    assert_eq!((r.shimmer_rms, r.rhythm), (Some(0.0), vec![0.0; 5]));
    // The other way round it is a constant error inside the window.
    let r = uniform_error(|t| if t < 4 { 0.0 } else { STEP });
    check_rhythm(&r, [STEP * STEP, 0.0, 0.0, 0.0, 0.0]).unwrap();
}

// At a fiftieth of the contrast no pixel changes by more than 0.7 / 50 = 0.014,
// which is below the default threshold of 0.02.
#[test]
fn the_ghost_fit_leaves_out_small_changes() {
    let scene = moving_disk();
    let truth = scene.truth();
    let faint: Vec<Image> = scene
        .reference()
        .iter()
        .map(|r| r.map(|_, _, _, v| 0.5 + (v - 0.5) / 50.0))
        .collect();
    let out = inject(&Injector::Ghost { alpha: 0.5 }, &faint, &truth, 0).unwrap();
    let r = score(&out, &faint, &truth);
    assert_eq!((r.ghost_weight, r.ghost_weights), (None, vec![]));
    let every_pixel = TemporalOptions {
        ghost_tau: 0.0,
        ..TemporalOptions::default()
    };
    let r = score_with(&out, &faint, &truth, &every_pixel);
    assert_eq!(r.ghost_weights.len(), 4);
}

#[test]
fn a_scene_without_change_has_no_ghost_weights() {
    let r = uniform_error(alternating);
    assert_eq!((r.ghost_weight, r.ghost_weights), (None, vec![]));
    assert_eq!(r.ghost_separation, Some(0.0));
}

#[test]
fn the_report_survives_json() {
    let r = read_noise(0.03);
    let text = serde_json::to_string(&r).unwrap();
    assert_eq!(serde_json::from_str::<TemporalReport>(&text).unwrap(), r);
}

#[test]
fn a_report_with_an_unknown_field_is_refused() {
    let mut value = serde_json::to_value(read_noise(0.03)).unwrap();
    value["extra"] = 1.into();
    assert!(serde_json::from_value::<TemporalReport>(value).is_err());
}

// The separation is a property of the reference and the settings: a ghost and
// fresh noise on the same reference have different weights and one separation.
#[test]
fn the_separation_does_not_depend_on_the_output() {
    let scene = moving_disk();
    let (reference, truth) = (scene.reference(), scene.truth());
    let ghost = inject(&Injector::Ghost { alpha: 0.5 }, &reference, &truth, 0).unwrap();
    let noisy = inject(&Injector::Shimmer { sigma: 0.05 }, &reference, &truth, 3).unwrap();
    let (a, b) = (
        score(&ghost, &reference, &truth),
        score(&noisy, &reference, &truth),
    );
    let separation = a.ghost_separation.unwrap();
    assert!(separation > 0.0 && separation <= 1.0, "{separation}");
    assert_eq!(a.ghost_separation, b.ghost_separation);
    assert_ne!(a.ghost_weight, b.ghost_weight);
}

/// The checker of the small datasets: 6 frames of 24 x 18 pixels.
fn small_checker(ghost_tau: f64) -> TemporalOptions {
    TemporalOptions {
        window: 4,
        ghost_lags: 2,
        ghost_tau,
        max_age: 3,
    }
}

/// The report of the reference itself on the one sequence of a small dataset.
fn small_report(name: &str, layers: Value, checker: &TemporalOptions) -> TemporalReport {
    let dataset = written(name, &sequence([24, 18], 6, 4, 0, layers));
    let loaded = LoadedSequence::read(&dataset, "s").unwrap();
    loaded.score(&loaded.reference, checker).unwrap().0
}

fn plane_layer(texture: Value) -> Value {
    json!({ "shape": { "kind": "plane" }, "texture": texture })
}

fn noise(cell: u32, seed: u32, lo: f64, hi: f64) -> Value {
    json!({ "kind": "value_noise", "cell": cell, "seed": seed, "lo": lo, "hi": hi })
}

// A rectangle of 6 x 4 pixels moves 3 pixels right per frame over a still plane,
// and stays inside the picture. Its edges are on pixel borders, so the pixels
// that were under it one frame ago and are not now are 3 columns of 4 rows,
// 12 in each of the 5 frames after the first: 60.
#[test]
fn uncovered_pixels_are_counted_over_all_frames() {
    let rectangle = json!({
        "shape": { "kind": "rect", "half_width": 3, "half_height": 2 },
        "texture": noise(3, 2, 0.7, 0.95),
        "motion": { "center": [6, 9], "velocity": [3, 0] }
    });
    let layers = json!([plane_layer(noise(2, 1, 0.1, 0.35)), rectangle]);
    let r = small_report("metrics-uncovered", layers, &small_checker(0.02));
    assert_eq!(r.uncovered_pixels, 60);
}

// A sine of period p that slides by v per frame: the older frames are sums of
// the same two waves, phase-shifted by 2 pi v / p = phi per lag. The two
// regressors then differ in direction by phi / 2, and the separation of two
// regressors is sin^2 of that angle: 0.0011 for v = 0.25 and p = 24.
#[test]
fn a_slow_slide_of_smooth_texture_is_not_separated() {
    let wave = json!({ "kind": "sine", "period": 24, "angle": 0, "lo": 0.1, "hi": 0.9 });
    let layers = json!([{
        "shape": { "kind": "plane" },
        "texture": wave,
        "motion": { "velocity": [0.25, 0] }
    }]);
    let r = small_report("metrics-slow-slide", layers, &small_checker(0.001));
    let separation = r.ghost_separation.unwrap();
    assert!(separation < 0.05, "{separation}");
}

// Fine noise on a disk that moves by 3 pixels per frame: each older frame brings
// values that the newer ones do not have, so the regressors are far from parallel.
#[test]
fn a_fast_disk_over_fine_texture_is_separated() {
    let disk = json!({
        "shape": { "kind": "disk", "radius": 6 },
        "texture": noise(1, 2, 0.7, 0.95),
        "motion": { "center": [6, 9], "velocity": [3, 0] }
    });
    let layers = json!([plane_layer(noise(1, 1, 0.1, 0.35)), disk]);
    let r = small_report("metrics-fast-disk", layers, &small_checker(0.02));
    let separation = r.ghost_separation.unwrap();
    assert!(separation > 0.05, "{separation}");
}

fn refuses(output: &[Image], reference: &[Image], truth: &[FrameTruth], opt: &TemporalOptions) {
    let seq = Sequence {
        output,
        reference: Some(reference),
        truth,
    };
    assert!(evaluate(&seq, opt).is_err());
}

#[test]
fn sequences_that_do_not_fit_together_are_refused() {
    let opt = TemporalOptions::default();
    let (r, truth) = (still().reference(), still().truth());
    refuses(&r[1..], &r, &truth, &opt);
    refuses(&r, &r[1..], &truth, &opt);
    refuses(&r[..1], &r[..1], &truth[..1], &opt);
    refuses(&[], &[], &[], &opt);
    let linear: Vec<Image> = r.iter().map(|f| f.to_transfer(Transfer::Linear)).collect();
    refuses(&r, &linear, &truth, &opt);
    let mut narrow = r.clone();
    narrow[3] = Image::new(WIDTH - 1, HEIGHT, 1, Transfer::Srgb);
    refuses(&narrow, &r, &truth, &opt);
    let mut broken = r.clone();
    broken[3].data[7] = f32::NAN;
    refuses(&broken, &r, &truth, &opt);
    // Nothing has a history: there is no pixel to score.
    let first = vec![FrameTruth::first_frame(WIDTH, HEIGHT); r.len()];
    refuses(&r, &r, &first, &opt);
}

#[test]
fn options_outside_their_range_are_refused() {
    let (r, truth) = (still().reference(), still().truth());
    let ok = TemporalOptions::default();
    assert_eq!(
        (ok.window, ok.ghost_lags, ok.ghost_tau, ok.max_age),
        (8, 4, 0.02, 16)
    );
    for opt in [
        TemporalOptions {
            window: 1,
            ..ok.clone()
        },
        TemporalOptions {
            ghost_lags: 0,
            ..ok.clone()
        },
        TemporalOptions {
            ghost_tau: f64::NAN,
            ..ok.clone()
        },
        TemporalOptions {
            max_age: 255,
            ..ok.clone()
        },
    ] {
        refuses(&r, &r, &truth, &opt);
    }
    // An odd window reports bins up to its half, rounded down.
    let five = TemporalOptions { window: 5, ..ok };
    assert_eq!(score_with(&r, &r, &truth, &five).rhythm.len(), 3);
}
