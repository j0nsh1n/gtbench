//! Judging a score file against a baseline (SPEC.md sections 9.2 and 10).

mod dataset_fixture;
mod temporal_scene;

use dataset_fixture::{disk_layers, folder, text, tool, written};
use gtbench::compare::{compare, Allowances, Comparison};
use gtbench::harness::System;
use gtbench::recipe::{to_json, ItemId};
use gtbench::suite::{Scores, SCORES_FILE, SCORES_SCHEMA};
use gtbench::temporal::{inject, Injector, TemporalOptions, TemporalReport, SCORING_VERSION};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use temporal_scene::{moving_disk, score};

fn id(name: &str) -> ItemId {
    ItemId::try_from(name.to_string()).unwrap()
}

/// Every figure is a power of two or a sum of them, so that the allowances of
/// `exact()` give limits that are exact in binary. `uncovered` decides whether the
/// ages are judged.
fn report(uncovered: u64) -> TemporalReport {
    TemporalReport {
        frames: 6,
        valid_pixels: 1000,
        uncovered_pixels: uncovered,
        warp_rms: 0.25,
        blend_q: 0.5,
        error_rms: Some(1.0),
        residual_rms: Some(2.0),
        persistence: Some(0.5),
        shimmer_rms: Some(4.0),
        rhythm: vec![0.5, 0.25, 0.125],
        ghost_weights: vec![0.25, 0.25],
        ghost_weight: Some(0.5),
        ghost_separation: Some(0.5),
        age_curve: vec![
            Some(4.0),
            Some(2.0),
            Some(1.0),
            Some(0.5),
            Some(0.25),
            Some(0.25),
        ],
        steady_error: Some(0.25),
        fresh_penalty: Some(16.0),
        frames_to_recover: Some(4),
        flicker_rms: Some(0.5),
        psnr_db: Some(30.0),
        ssim: Some(0.5),
    }
}

/// No uncovered pixel: only the six plain figures are judged.
fn plain() -> TemporalReport {
    report(0)
}

/// Uncovered pixels: the four ages are judged too.
fn rich() -> TemporalReport {
    report(40)
}

fn checker() -> TemporalOptions {
    TemporalOptions {
        window: 4,
        ghost_lags: 2,
        ghost_tau: 0.02,
        max_age: 5,
    }
}

fn scores(sequences: Vec<(&str, TemporalReport)>) -> Scores {
    Scores {
        schema: SCORES_SCHEMA.to_string(),
        manifest_sha256: "ab".repeat(32),
        spec: "gtbench.spec/1".to_string(),
        scoring: SCORING_VERSION.to_string(),
        system: System::Builtin {
            name: "bilinear".to_string(),
        },
        checker: checker(),
        sequences: sequences
            .into_iter()
            .map(|(name, report)| (id(name), report))
            .collect(),
    }
}

/// The two sequences of most tests: `plain` judges 6 figures, `rich` 10.
fn base() -> Scores {
    scores(vec![("plain", plain()), ("rich", rich())])
}

fn of<'a>(scores: &'a mut Scores, name: &str) -> &'a mut TemporalReport {
    scores
        .sequences
        .iter_mut()
        .find(|(key, _)| key.as_str() == name)
        .unwrap()
        .1
}

fn judge(current: &Scores, baseline: &Scores) -> Comparison {
    compare(current, baseline, &Allowances::default()).unwrap()
}

/// A row of the table of SPEC 9.2, as the tests see it.
struct Row {
    name: &'static str,
    set: fn(&mut TemporalReport, Option<f64>),
    /// The value in `rich()`.
    was: f64,
    /// A value that is worse than `rich()` by ten of the default allowances.
    ten_worse: f64,
    /// The last value that passes with the allowances of `exact()`.
    limit: f64,
    /// Whether a larger value is the worse one.
    higher_is_worse: bool,
}

const ROWS: [Row; 10] = [
    Row {
        name: "error_rms",
        set: |r, v| r.error_rms = v,
        was: 1.0,
        // 1 + 10 * 0.05
        ten_worse: 1.5,
        limit: 1.25,
        higher_is_worse: true,
    },
    Row {
        name: "residual_rms",
        set: |r, v| r.residual_rms = v,
        was: 2.0,
        // 2 + 10 * 0.1
        ten_worse: 3.0,
        limit: 2.5,
        higher_is_worse: true,
    },
    Row {
        name: "shimmer_rms",
        set: |r, v| r.shimmer_rms = v,
        was: 4.0,
        // 4 + 10 * 0.2
        ten_worse: 6.0,
        limit: 5.0,
        higher_is_worse: true,
    },
    Row {
        name: "flicker_rms",
        set: |r, v| r.flicker_rms = v,
        was: 0.5,
        // 0.5 + 10 * 0.025
        ten_worse: 0.75,
        limit: 0.625,
        higher_is_worse: true,
    },
    Row {
        name: "psnr_db",
        set: |r, v| r.psnr_db = v,
        was: 30.0,
        // 30 - 10 * 0.1
        ten_worse: 29.0,
        limit: 29.75,
        higher_is_worse: false,
    },
    Row {
        name: "ssim",
        set: |r, v| r.ssim = v,
        was: 0.5,
        // 0.5 - 10 * 0.002
        ten_worse: 0.48,
        limit: 0.375,
        higher_is_worse: false,
    },
    Row {
        name: "age_curve[0]",
        set: |r, v| r.age_curve[0] = v,
        was: 4.0,
        // 4 + 10 * 0.2
        ten_worse: 6.0,
        limit: 5.0,
        higher_is_worse: true,
    },
    Row {
        name: "age_curve[1]",
        set: |r, v| r.age_curve[1] = v,
        was: 2.0,
        // 2 + 10 * 0.1
        ten_worse: 3.0,
        limit: 2.5,
        higher_is_worse: true,
    },
    Row {
        name: "age_curve[2]",
        set: |r, v| r.age_curve[2] = v,
        was: 1.0,
        // 1 + 10 * 0.05
        ten_worse: 1.5,
        limit: 1.25,
        higher_is_worse: true,
    },
    Row {
        name: "age_curve[3]",
        set: |r, v| r.age_curve[3] = v,
        was: 0.5,
        // 0.5 + 10 * 0.025
        ten_worse: 0.75,
        limit: 0.625,
        higher_is_worse: true,
    },
];

/// Allowances that are exact in binary: 25 %, and a floor of 0.125.
/// With the figures of `rich()` every limit of `ROWS` follows.
fn exact() -> Allowances {
    Allowances {
        relative: 0.25,
        error_floor: 0.125,
        psnr_db: 0.25,
        ssim: 0.125,
    }
}

/// The figures that only `rich()` has judged.
fn only_rich(name: &str) -> bool {
    name.starts_with("age_curve")
}

#[test]
fn the_default_allowances_are_those_of_the_table() {
    let a = Allowances::default();
    assert_eq!((a.relative, a.error_floor), (0.05, 0.0005));
    assert_eq!((a.psnr_db, a.ssim), (0.1, 0.002));
}

#[test]
fn equal_files_have_nothing_worse() {
    let found = judge(&base(), &base());
    assert_eq!((found.judged, found.worse.len()), (16, 0));
    // Six figures of the plain sequence, ten of the other.
    let alone = |name: &str, report| scores(vec![(name, report)]);
    assert_eq!(
        judge(&alone("plain", plain()), &alone("plain", plain())).judged,
        6
    );
    assert_eq!(
        judge(&alone("rich", rich()), &alone("rich", rich())).judged,
        10
    );
}

#[test]
fn one_figure_ten_allowances_worse_is_the_only_one_reported() {
    for name in ["plain", "rich"] {
        for row in &ROWS {
            if name == "plain" && only_rich(row.name) {
                continue;
            }
            let mut current = base();
            (row.set)(of(&mut current, name), Some(row.ten_worse));
            let found = judge(&current, &base());
            assert_eq!(found.judged, 16, "{name} {}", row.name);
            assert_eq!(
                found.worse.len(),
                1,
                "{name} {}: {:?}",
                row.name,
                found.worse
            );
            let worse = &found.worse[0];
            assert_eq!(
                (worse.sequence.as_str(), worse.figure),
                (name, row.name),
                "{:?}",
                found.worse
            );
            assert_eq!(worse.current, Some(row.ten_worse));
        }
    }
}

#[test]
fn every_figure_better_is_nothing() {
    let mut current = base();
    for name in ["plain", "rich"] {
        let r = of(&mut current, name);
        r.error_rms = Some(0.5);
        r.residual_rms = Some(1.0);
        r.shimmer_rms = Some(2.0);
        r.flicker_rms = Some(0.25);
        r.psnr_db = Some(40.0);
        r.ssim = Some(0.75);
        r.age_curve = vec![Some(0.5); 6];
    }
    let found = judge(&current, &base());
    assert_eq!(
        (found.judged, found.worse.len()),
        (16, 0),
        "{:?}",
        found.worse
    );
}

// What the table does not judge may change as much as it likes, the ghost weight included; so
// may the ages of a sequence that has no uncovered pixels.
#[test]
fn figures_that_are_not_judged_do_not_count() {
    let mut current = base();
    for name in ["plain", "rich"] {
        let r = of(&mut current, name);
        r.frames = 60;
        r.valid_pixels = 1;
        r.warp_rms = 100.0;
        r.blend_q = 100.0;
        r.persistence = Some(-1.0);
        r.rhythm = vec![9.0; 3];
        r.ghost_weights = vec![50.0, -50.0];
        r.ghost_weight = Some(-100.0);
        r.ghost_separation = Some(0.0);
        r.steady_error = Some(100.0);
        r.fresh_penalty = Some(1000.0);
        r.frames_to_recover = Some(1000);
        r.age_curve[4] = Some(100.0);
        r.age_curve[5] = None;
    }
    let plain = of(&mut current, "plain");
    plain.age_curve[..4].fill(Some(100.0));
    let found = judge(&current, &base());
    assert_eq!(
        (found.judged, found.worse.len()),
        (16, 0),
        "{:?}",
        found.worse
    );
}

#[test]
fn exactly_at_the_limit_passes_and_one_step_beyond_fails() {
    for row in &ROWS {
        let beyond = if row.higher_is_worse {
            row.limit.next_up()
        } else {
            row.limit.next_down()
        };
        let mut at = base();
        (row.set)(of(&mut at, "rich"), Some(row.limit));
        let found = compare(&at, &base(), &exact()).unwrap();
        assert!(found.worse.is_empty(), "{}: {:?}", row.name, found.worse);

        let mut over = base();
        (row.set)(of(&mut over, "rich"), Some(beyond));
        let found = compare(&over, &base(), &exact()).unwrap();
        assert_eq!(found.worse.len(), 1, "{}: {:?}", row.name, found.worse);
        let worse = &found.worse[0];
        assert_eq!(worse.figure, row.name);
        assert_eq!((worse.limit, worse.baseline), (row.limit, row.was));
    }
}

#[test]
fn a_baseline_of_zero_uses_the_floor() {
    let floor = 0.0005;
    for row in ROWS
        .iter()
        .filter(|row| !matches!(row.name, "psnr_db" | "ssim"))
    {
        let mut baseline = base();
        (row.set)(of(&mut baseline, "rich"), Some(0.0));
        let mut at = baseline.clone();
        (row.set)(of(&mut at, "rich"), Some(floor));
        assert!(judge(&at, &baseline).worse.is_empty(), "{}", row.name);
        let mut over = baseline.clone();
        (row.set)(of(&mut over, "rich"), Some(floor * 1.1));
        let found = judge(&over, &baseline);
        assert_eq!(found.worse.len(), 1, "{}: {:?}", row.name, found.worse);
        assert_eq!(
            (found.worse[0].figure, found.worse[0].limit),
            (row.name, floor)
        );
    }
}

#[test]
fn a_judged_figure_missing_now_is_worse_and_one_missing_in_the_baseline_is_not_judged() {
    for row in ROWS.iter().filter(|row| row.name != "psnr_db") {
        let mut current = base();
        (row.set)(of(&mut current, "rich"), None);
        let found = judge(&current, &base());
        assert_eq!(found.judged, 16, "{}", row.name);
        assert_eq!(found.worse.len(), 1, "{}: {:?}", row.name, found.worse);
        let worse = &found.worse[0];
        assert_eq!((worse.figure, worse.current), (row.name, None));

        let mut baseline = base();
        (row.set)(of(&mut baseline, "rich"), None);
        let found = judge(&base(), &baseline);
        assert_eq!((found.judged, found.worse.len()), (15, 0), "{}", row.name);
    }
}

// `null` is an infinite PSNR: every frame equals its reference.
#[test]
fn a_null_psnr_is_infinite() {
    let with = |baseline: Option<f64>, current: Option<f64>| {
        let (mut b, mut c) = (base(), base());
        of(&mut b, "plain").psnr_db = baseline;
        of(&mut c, "plain").psnr_db = current;
        judge(&c, &b)
    };
    for infinite in [None, Some(f64::INFINITY)] {
        // Infinite against infinite is equal, and is judged.
        let found = with(infinite, infinite);
        assert_eq!((found.judged, found.worse.len()), (16, 0));
        // Finite against an infinite baseline is worse, by any amount.
        for finite in [50.0, 1000.0] {
            let found = with(infinite, Some(finite));
            assert_eq!(found.worse.len(), 1, "{finite}");
            let worse = &found.worse[0];
            assert_eq!((worse.figure, worse.current), ("psnr_db", Some(finite)));
            assert!(worse.baseline.is_infinite());
            assert!(!worse.limit.is_nan() && worse.limit.is_infinite());
        }
        // Infinite against a finite baseline is better.
        assert!(with(Some(30.0), infinite).worse.is_empty());
    }
    assert!(with(Some(f64::INFINITY), None).worse.is_empty());
}

fn refused(current: &Scores, baseline: &Scores, parts: &[&str]) {
    let error = compare(current, baseline, &Allowances::default()).unwrap_err();
    for part in parts {
        assert!(error.0.contains(part), "{part} is not in: {error}");
    }
    assert_eq!(error.0.lines().count(), 1, "{error}");
}

#[test]
fn files_that_measure_different_things_are_not_compared() {
    let different = |edit: &dyn Fn(&mut Scores)| {
        let mut current = base();
        edit(&mut current);
        current
    };
    refused(
        &different(&|s| s.manifest_sha256 = "cd".repeat(32)),
        &base(),
        &["manifest_sha256"],
    );
    refused(
        &different(&|s| s.spec = "gtbench.spec/2".to_string()),
        &base(),
        &["spec", "gtbench.spec/2"],
    );
    refused(
        &different(&|s| s.scoring = "gtbench.scoring/0".to_string()),
        &base(),
        &["scoring", "gtbench.scoring/0"],
    );
    refused(
        &different(&|s| s.checker.window = 5),
        &base(),
        &["checker.window", "5", "4"],
    );
    refused(
        &different(&|s| s.checker.ghost_lags = 3),
        &base(),
        &["checker.ghost_lags"],
    );
    refused(
        &different(&|s| s.checker.ghost_tau = 0.03),
        &base(),
        &["checker.ghost_tau"],
    );
    refused(
        &different(&|s| s.checker.max_age = 6),
        &base(),
        &["checker.max_age"],
    );
    refused(
        &different(&|s| {
            s.sequences.remove(&id("rich"));
        }),
        &base(),
        &["\"rich\"", "missing"],
    );
    refused(
        &different(&|s| {
            s.sequences.insert(id("zebra"), plain());
        }),
        &base(),
        &["\"zebra\"", "extra"],
    );
    refused(
        &different(&|s| of(s, "rich").uncovered_pixels = 41),
        &base(),
        &["\"rich\"", "uncovered_pixels", "41", "40"],
    );
    // The first difference is the one that is named.
    refused(
        &different(&|s| {
            s.spec = "gtbench.spec/2".to_string();
            s.checker.window = 5;
        }),
        &base(),
        &["spec"],
    );
    let (other_hash, other_window) = (
        different(&|s| s.manifest_sha256 = "cd".repeat(32)),
        different(&|s| s.checker.window = 5),
    );
    let error = compare(&other_window, &other_hash, &Allowances::default()).unwrap_err();
    assert!(error.0.contains("manifest_sha256"), "{error}");
}

#[test]
fn only_the_system_may_differ() {
    let mut current = base();
    current.system = System::Command {
        argv: vec!["upscale".to_string(), "--fast".to_string()],
        gpu: true,
    };
    let found = judge(&current, &base());
    assert_eq!((found.judged, found.worse.len()), (16, 0));
}

// ---- through the command line ----

/// Writes score files into a new folder of this test and returns the folder.
fn files(name: &str, contents: &[(&str, &Scores)]) -> PathBuf {
    let dir = folder(name);
    for (file, scores) in contents {
        std::fs::write(dir.join(file), to_json(scores).unwrap()).unwrap();
    }
    dir
}

/// Exit code, standard output and standard error of `gtbench compare`.
fn compared(current: &Path, baseline: &Path) -> (i32, String, String) {
    let output = tool(&["compare", text(current), text(baseline)])
        .output()
        .unwrap();
    (
        output.status.code().unwrap(),
        String::from_utf8(output.stdout).unwrap(),
        String::from_utf8(output.stderr).unwrap(),
    )
}

#[test]
fn the_command_says_which_figure_of_which_sequence_is_worse() {
    let mut worse = base();
    of(&mut worse, "rich").error_rms = Some(1.5);
    of(&mut worse, "plain").ssim = Some(0.25);
    of(&mut worse, "rich").age_curve[3] = None;
    let dir = files(
        "compare-lines",
        &[("base.json", &base()), ("worse.json", &worse)],
    );
    let (base_file, worse_file) = (dir.join("base.json"), dir.join("worse.json"));

    // Equal files.
    let (code, out, err) = compared(&base_file, &base_file);
    assert_eq!(
        (code, out.as_str(), err.as_str()),
        (0, "16 figures in 2 sequences judged, none is worse\n", "")
    );

    // By sequence, then by the table; a missing figure reads `missing`.
    let (code, out, err) = compared(&worse_file, &base_file);
    assert_eq!(code, 1);
    assert_eq!(
        out,
        "plain: ssim 0.250000, baseline 0.500000, limit 0.498000\n\
         rich: error_rms 1.500000, baseline 1.000000, limit 1.050000\n\
         rich: age_curve[3] missing, baseline 0.500000, limit 0.525000\n"
    );
    assert_eq!(
        err,
        "gtbench: 3 of 16 figures are worse than the baseline\n"
    );
}

#[test]
fn the_command_refuses_what_it_cannot_compare() {
    let mut other = base();
    other.manifest_sha256 = "cd".repeat(32);
    let dir = files(
        "compare-refused",
        &[("base.json", &base()), ("other.json", &other)],
    );
    let (base_file, other_file) = (dir.join("base.json"), dir.join("other.json"));
    let (code, out, err) = compared(&other_file, &base_file);
    assert_eq!((code, out.as_str()), (2, ""));
    assert!(
        err.starts_with("gtbench: ") && err.contains("manifest_sha256"),
        "{err}"
    );
    assert_eq!(err.lines().count(), 1, "{err}");
}

#[test]
fn the_command_reads_a_score_file_strictly() {
    let dir = files("compare-strict", &[("base.json", &base())]);
    let base_file = dir.join("base.json");
    let good = std::fs::read_to_string(&base_file).unwrap();
    let bad = |name: &str, text_of_file: String, parts: &[&str]| {
        let file = dir.join(name);
        std::fs::write(&file, text_of_file).unwrap();
        let (code, out, err) = compared(&file, &base_file);
        assert_eq!((code, out.as_str()), (2, ""), "{name}: {err}");
        assert_eq!(err.lines().count(), 1, "{name}: {err}");
        assert!(err.contains(text(&file)), "{name}: {err}");
        for part in parts {
            assert!(err.contains(part), "{name}: {part} is not in: {err}");
        }
    };
    bad(
        "unknown.json",
        good.replacen("{\n", "{\n  \"bogus\": 1,\n", 1),
        &["bogus"],
    );
    assert!(good.contains("\"error_rms\": 1.0"));
    bad(
        "broken-number.json",
        good.replacen("\"error_rms\": 1.0", "\"error_rms\": 1e999", 1),
        &["out of range"],
    );
    bad(
        "schema.json",
        good.replacen("gtbench.scores/1", "gtbench.scores/2", 1),
        &["schema"],
    );
    bad("empty.json", String::new(), &[]);
    bad(
        "unknown-setting.json",
        good.replacen("\"checker\": {\n", "\"checker\": {\n    \"bogus\": 1,\n", 1),
        &["bogus"],
    );
    let mut nothing = base();
    nothing.sequences.clear();
    bad(
        "no-sequences.json",
        to_json(&nothing).unwrap(),
        &["sequences is empty"],
    );
}

// A figure that got lost must not read as one that is not defined: a lost psnr_db would
// be infinite, and pass.
#[test]
fn a_field_that_is_not_in_the_file_is_refused() {
    let dir = files("compare-lost-field", &[("base.json", &base())]);
    let base_file = dir.join("base.json");
    let good: Value = serde_json::to_value(base()).unwrap();
    let fields = good["sequences"]["rich"].as_object().unwrap();
    assert_eq!(fields.len(), 20);
    for name in fields.keys() {
        let mut lost = good.clone();
        lost["sequences"]["rich"]
            .as_object_mut()
            .unwrap()
            .remove(name);
        let file = dir.join("lost.json");
        std::fs::write(&file, lost.to_string()).unwrap();
        for (now, was) in [(&file, &base_file), (&base_file, &file)] {
            let (code, out, err) = compared(now, was);
            assert_eq!((code, out.as_str()), (2, ""), "{name}: {err}");
            assert!(err.contains(name.as_str()), "{name}: {err}");
        }
    }
}

// A figure just over its limit must not be printed as equal to it.
#[test]
fn a_figure_just_over_its_limit_reads_as_larger() {
    let mut current = base();
    of(&mut current, "rich").error_rms = Some(1.05002);
    let dir = files(
        "compare-digits",
        &[("base.json", &base()), ("now.json", &current)],
    );
    let (code, out, _) = compared(&dir.join("now.json"), &dir.join("base.json"));
    assert_eq!(code, 1);
    assert_eq!(
        out,
        "rich: error_rms 1.050020, baseline 1.000000, limit 1.050000\n"
    );
}

#[test]
fn the_command_needs_two_operands_and_no_more() {
    let dir = files("compare-operands", &[("base.json", &base())]);
    let file = dir.join("base.json");
    let f = text(&file);
    for (args, part) in [
        (vec!["compare"], "SCORES is missing"),
        (vec!["compare", f], "BASELINE is missing"),
        (vec!["compare", f, f, f], "unexpected argument"),
        (vec!["compare", f, f, "--quick"], "--quick"),
        (vec!["compare", "--window", "4", f, f], "--window"),
        (vec!["compare", f, "no-such-file.json"], "no-such-file.json"),
    ] {
        let output = tool(&args).output().unwrap();
        let message = String::from_utf8(output.stderr).unwrap();
        assert_eq!(output.status.code(), Some(2), "{args:?}: {message}");
        assert_eq!(message.lines().count(), 1, "{message}");
        assert!(message.contains(part), "{part} is not in: {message}");
        assert_eq!(output.stdout, b"");
    }
}

// ---- end to end ----

/// Three clips of the same disk, seen from inputs that are 1.5, 2 and 3 times smaller.
fn clips() -> Value {
    let clip = |name: &str, width: usize, height: usize| {
        json!({
            "id": name,
            "scene": { "width": 24, "height": 18, "layers": disk_layers([6, 9], 5) },
            "frames": 6,
            "ref_samples": 4,
            "in_width": width,
            "in_height": height,
            "jitter_period": 4,
            "input_ops": []
        })
    };
    json!({
        "schema": "gtbench.recipe/1",
        "seed": "0x7",
        "sequences": [clip("x1-5", 16, 12), clip("x2", 12, 9), clip("x3", 8, 6)]
    })
}

/// Runs the suite of a built-in system into a new folder beside `dataset`; returns its score file.
fn suite_scores(dataset: &Path, folder: &str, system: &str) -> PathBuf {
    let out = dataset.with_file_name(folder);
    let output = tool(&["suite", "--dataset", text(dataset), "--out", text(&out)])
        .args(["--window", "4", "--ghost-lags", "2", "--max-age", "3"])
        .args(["--builtin", system])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(0));
    out.join(SCORES_FILE)
}

// Without the neighbourhood clamp the history of an uncovered pixel shows what was there before.
#[test]
fn a_ghosting_upscaler_is_worse_than_its_clamped_baseline() {
    let dataset = written("compare-end-to-end", &clips());
    let clamped = suite_scores(&dataset, "suite-clamped", "accumulate:0.9:clamp");
    let ghosting = suite_scores(&dataset, "suite-ghosting", "accumulate:0.9");

    let (code, out, err) = compared(&ghosting, &clamped);
    assert_eq!(code, 1, "{err}");
    for clip in ["x1-5", "x2", "x3"] {
        let named = format!("{clip}: age_curve[0] ");
        assert!(
            out.lines().any(|line| line.starts_with(&named)),
            "{clip} is not named for age_curve[0]: {out}"
        );
    }
    assert!(err.contains("figures are worse than the baseline"), "{err}");

    let (code, out, err) = compared(&clamped, &clamped);
    assert_eq!((code, err.as_str()), (0, ""));
    assert!(
        out.ends_with(" in 3 sequences judged, none is worse\n"),
        "{out}"
    );
}

// ---- the injectors of SPEC 6 against the clean report ----

#[test]
fn each_injected_fault_is_found_in_its_figure() {
    let scene = moving_disk();
    let (reference, truth) = (scene.reference(), scene.truth());
    let clean = score(&reference, &reference, &truth);
    assert!(clean.uncovered_pixels > 0);
    let faults = [
        ("1-blur", Injector::Blur { sigma: 1.0 }, "error_rms"),
        (
            "2-flicker",
            Injector::Flicker { amplitude: 0.05 },
            "flicker_rms",
        ),
        (
            "3-shimmer",
            Injector::Shimmer { sigma: 0.05 },
            "shimmer_rms",
        ),
        ("4-ghost", Injector::Ghost { alpha: 0.5 }, "age_curve[0]"),
    ];
    let mut spoiled = Vec::new();
    for (name, injector, _) in &faults {
        let frames = inject(injector, &reference, &truth, 7).unwrap();
        spoiled.push((*name, score(&frames, &reference, &truth)));
    }
    let baseline = scores(
        faults
            .iter()
            .map(|(name, ..)| (*name, clean.clone()))
            .collect(),
    );
    let current = scores(spoiled);

    let found = judge(&current, &baseline);
    // Six plain figures and four ages in each of four clips.
    assert_eq!(found.judged, 40);
    let order: Vec<&str> = found.worse.iter().map(|w| w.sequence.as_str()).collect();
    assert!(order.is_sorted(), "{order:?}");
    for (name, injector, figure) in &faults {
        let hit = found
            .worse
            .iter()
            .any(|w| w.sequence.as_str() == *name && w.figure == *figure);
        assert!(
            hit,
            "{injector:?} is not found in {figure}: {:?}",
            found.worse
        );
    }

    let same = judge(&baseline, &baseline);
    assert_eq!((same.judged, same.worse.len()), (40, 0));
}
