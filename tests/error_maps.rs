//! The maps behind the figures as numbers, and the masks of the pixels they count (SPEC.md sections 9.3 and 10).

mod dataset_fixture;

use dataset_fixture::{folder, gtbench, plane, sequence, text, tiny, tool, written};
use gtbench::harness::{frame_file, LoadedSequence, RunRecord};
use gtbench::image::{Image, Transfer};
use gtbench::npy::{Npy, NpyData};
use gtbench::temporal::TemporalReport;
use gtbench::truth::status;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// A window that fits the 4 frames of `tiny()`.
const CHECKER: [&str; 6] = ["--window", "4", "--ghost-lags", "2", "--max-age", "2"];

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> T {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// The dataset of `recipe` and its first sequence in memory.
fn loaded(name: &str, recipe: &Value) -> (PathBuf, LoadedSequence) {
    let dataset = written(name, recipe);
    let id = recipe["sequences"][0]["id"].as_str().unwrap();
    let sequence = LoadedSequence::read(&dataset, id).unwrap();
    (dataset, sequence)
}

/// Writes frames that are `change(t, pixel, value)` of the reference, as sRGB.
fn outputs(
    dataset: &Path,
    sequence: &LoadedSequence,
    change: impl Fn(usize, usize, f32) -> f32,
) -> PathBuf {
    let dir = dataset.with_file_name("outputs");
    std::fs::create_dir_all(&dir).unwrap();
    for (t, reference) in sequence.reference.iter().enumerate() {
        let width = reference.width;
        let frame = reference.map(|x, y, _, v| change(t, y * width + x, v));
        Npy::from_image(&frame)
            .write(&dir.join(frame_file(t as u32)))
            .unwrap();
    }
    let result = json!({ "schema": "gtbench.result/1", "transfer": "srgb" });
    std::fs::write(dir.join("result.json"), result.to_string()).unwrap();
    dir
}

/// 0.1 above the reference everywhere, and 0.5 where the history is not valid.
fn offset(dataset: &Path, sequence: &LoadedSequence) -> PathBuf {
    outputs(dataset, sequence, |t, i, v| {
        let fresh = sequence.truth[t].status[i] != status::VALID;
        v + if fresh { 0.5 } else { 0.1 }
    })
}

/// The arguments of `gtbench temporal` on the first sequence of `dataset`.
fn temporal_args<'a>(dataset: &'a Path, id: &'a str, outputs: &'a Path) -> Vec<&'a str> {
    let mut args = vec!["temporal", "--dataset", text(dataset), "--sequence", id];
    args.extend(["--outputs", text(outputs)]);
    args
}

/// Scores `outputs` with `--maps`; returns the report and the folder of maps.
fn scored(dataset: &Path, id: &str, outputs: &Path, checker: &[&str]) -> (TemporalReport, PathBuf) {
    let maps = outputs.with_file_name("maps");
    let report = outputs.with_file_name("report.json");
    let mut args = temporal_args(dataset, id, outputs);
    args.extend(["--report", text(&report), "--maps", text(&maps)]);
    args.extend(checker);
    assert_eq!(gtbench(&args), (0, String::new()));
    (read_json(&report), maps)
}

fn floats(path: &Path) -> Vec<f32> {
    match Npy::read(path).unwrap().data {
        NpyData::F32(values) => values,
        other => panic!("{}: not <f4 but {other:?}", path.display()),
    }
}

fn bytes(path: &Path) -> Vec<u8> {
    match Npy::read(path).unwrap().data {
        NpyData::U8(values) => values,
        other => panic!("{}: not |u1 but {other:?}", path.display()),
    }
}

fn map(dir: &Path, kind: &str, t: usize) -> Vec<f32> {
    floats(&dir.join(format!("{kind}_{t:04}.npy")))
}

fn mask(dir: &Path, t: usize) -> Vec<u8> {
    bytes(&dir.join(format!("valid_{t:04}.npy")))
}

/// Sum of squares over the pixels that the mask names.
fn squares(values: &[f32], keep: &[u8]) -> f64 {
    assert_eq!(values.len(), keep.len());
    values
        .iter()
        .zip(keep)
        .filter(|(_, &k)| k == 1)
        .map(|(&v, _)| f64::from(v).powi(2))
        .sum()
}

/// The valid pixels of section 5, from the dataset's own status and motion: status 0 and
/// a sample position inside the hull of pixel centres. Frame 0 has none.
fn expected_valid(sequence: &LoadedSequence) -> Vec<Vec<u8>> {
    sequence
        .truth
        .iter()
        .enumerate()
        .map(|(t, truth)| {
            let (width, height) = (truth.width(), truth.height());
            (0..width * height)
                .map(|i| {
                    let (x, y) = (i % width, i / width);
                    let (dx, dy) = truth.flow.get(x, y);
                    let inside = |p: f32, side: usize| p >= 0.5 && p <= side as f32 - 0.5;
                    u8::from(
                        t > 0
                            && truth.status[i] == status::VALID
                            && inside(x as f32 + 0.5 + dx, width)
                            && inside(y as f32 + 0.5 + dy, height),
                    )
                })
                .collect()
        })
        .collect()
}

#[track_caller]
fn close(what: &str, got: f64, want: f64) {
    assert!(
        (got - want).abs() <= 1e-6 * want.abs(),
        "{what}: {got}, expected {want}"
    );
}

#[test]
fn the_figures_follow_from_the_files() {
    let (dataset, sequence) = loaded("maps-figures", &tiny());
    let (report, dir) = scored(&dataset, "disk", &offset(&dataset, &sequence), &CHECKER);
    let (mut n, mut all, mut error, mut error_all, mut residual) = (0u64, 0u64, 0.0, 0.0, 0.0);
    for t in 0..4 {
        let (valid, d) = (mask(&dir, t), map(&dir, "error", t));
        n += valid.iter().map(|&v| u64::from(v)).sum::<u64>();
        all += valid.len() as u64;
        error += squares(&d, &valid);
        error_all += squares(&d, &vec![1; d.len()]);
        residual += squares(&map(&dir, "residual", t), &valid);
    }
    assert_eq!(n, report.valid_pixels);
    let error_rms = (error / n as f64).sqrt();
    let residual_rms = (residual / n as f64).sqrt();
    close("error_rms", error_rms, report.error_rms.unwrap());
    close("residual_rms", residual_rms, report.residual_rms.unwrap());

    let shimmer = floats(&dir.join("shimmer.npy"));
    let followed = bytes(&dir.join("shimmer_valid.npy"));
    let m = followed.iter().map(|&v| u64::from(v)).sum::<u64>();
    let shimmer_sum = squares(&shimmer, &followed);
    let shimmer_rms = (shimmer_sum / m as f64).sqrt();
    close("shimmer_rms", shimmer_rms, report.shimmer_rms.unwrap());

    let psnr = -10.0 * (error_all / all as f64).log10();
    let got = report.psnr_db.unwrap();
    assert!(
        (got - psnr).abs() <= 1e-5,
        "psnr_db: {got}, from files {psnr}"
    );

    // Without its mask each figure comes out clearly different.
    for (what, with, without) in [
        ("error", error_rms, (error_all / all as f64).sqrt()),
        ("residual", residual_rms, (residual / all as f64).sqrt()),
        (
            "shimmer",
            shimmer_rms,
            (shimmer_sum / followed.len() as f64).sqrt(),
        ),
    ] {
        assert!(
            (without - with).abs() > 0.01 * with,
            "{what}: {with} and {without}"
        );
    }
}

#[test]
fn the_masks_are_the_pixels_that_the_figures_count() {
    let (dataset, sequence) = loaded("maps-masks", &tiny());
    let (_, dir) = scored(&dataset, "disk", &offset(&dataset, &sequence), &CHECKER);
    for (t, want) in expected_valid(&sequence).iter().enumerate() {
        let valid = mask(&dir, t);
        assert_eq!(&valid, want, "valid_{t:04}");
        let residual = map(&dir, "residual", t);
        assert!(residual
            .iter()
            .zip(&valid)
            .all(|(&r, &v)| v == 1 || r == 0.0));
    }
    let shimmer = floats(&dir.join("shimmer.npy"));
    let followed = bytes(&dir.join("shimmer_valid.npy"));
    assert!(followed.iter().all(|&v| v <= 1));
    assert!(followed.contains(&0) && followed.contains(&1));
    assert!(shimmer
        .iter()
        .zip(&followed)
        .all(|(&s, &v)| v == 1 || s == 0.0));
}

/// A still textured plane, 32 x 24, 4 frames without jitter.
fn still() -> Value {
    let texture = json!({ "kind": "value_noise", "cell": 4, "seed": 3, "lo": 0.3, "hi": 0.7 });
    sequence([32, 24], 4, 2, 0, plane(texture))
}

/// The pixel x = 3, y = 2.
const MARKED: usize = 2 * 32 + 3;

/// Every sample is `want(pixel)`.
#[track_caller]
fn holds(what: &str, values: &[f32], want: impl Fn(usize) -> f64) {
    assert_eq!(values.len(), 32 * 24, "{what}");
    for (i, &v) in values.iter().enumerate() {
        let want = want(i);
        assert!(
            (f64::from(v) - want).abs() <= 1e-6,
            "{what} at pixel {i}: {v}, expected {want}"
        );
    }
}

fn marked(value: f64) -> impl Fn(usize) -> f64 {
    move |i| if i == MARKED { value } else { 0.0 }
}

#[test]
fn one_changed_pixel_is_read_back_by_hand() {
    let (dataset, sequence) = loaded("maps-hand", &still());
    let out = outputs(&dataset, &sequence, |t, i, v| {
        if t == 1 && i == MARKED {
            v - 0.25
        } else {
            v
        }
    });
    let (_, dir) = scored(&dataset, "s", &out, &["--window", "4"]);
    holds("error_0001", &map(&dir, "error", 1), marked(-0.25));
    holds("residual_0001", &map(&dir, "residual", 1), marked(-0.25));
    holds("residual_0002", &map(&dir, "residual", 2), marked(0.25));
    for t in [0, 2, 3] {
        holds("error", &map(&dir, "error", t), |_| 0.0);
    }
    for t in [0, 3] {
        holds("residual", &map(&dir, "residual", t), |_| 0.0);
    }
    for t in 1..4 {
        assert_eq!(mask(&dir, t), vec![1; 32 * 24], "valid_{t:04}");
    }
    // The series of the marked point is 0, 0, -0.25, 0: mean -1/16, variance 3/256.
    let spread = 3f64.sqrt() / 16.0;
    holds("shimmer", &floats(&dir.join("shimmer.npy")), marked(spread));
    assert_eq!(bytes(&dir.join("shimmer_valid.npy")), vec![1; 32 * 24]);
}

#[test]
fn frame_zero_has_an_error_and_no_history() {
    let (dataset, sequence) = loaded("maps-frame-zero", &still());
    let out = outputs(&dataset, &sequence, |t, i, v| {
        if t == 0 || (t == 1 && i == MARKED) {
            v - 0.25
        } else {
            v
        }
    });
    let (report, dir) = scored(&dataset, "s", &out, &["--window", "4"]);
    holds("error_0000", &map(&dir, "error", 0), |_| -0.25);
    holds("residual_0000", &map(&dir, "residual", 0), |_| 0.0);
    assert_eq!(mask(&dir, 0), vec![0; 32 * 24]);
    // All of frame 0 and one pixel of frame 1, out of four frames.
    let psnr = -10.0 * (0.0625 * 769.0 / (4.0 * 768.0f64)).log10();
    let got = report.psnr_db.unwrap();
    assert!(
        (got - psnr).abs() <= 1e-5,
        "psnr_db: {got}, expected {psnr}"
    );
}

#[test]
fn a_sample_outside_the_hull_of_centres_is_not_valid() {
    let layers = json!([{
        "shape": { "kind": "plane" },
        "texture": { "kind": "value_noise", "cell": 4, "seed": 3, "lo": 0.3, "hi": 0.7 },
        "motion": { "velocity": [0.25, 0] }
    }]);
    let (dataset, sequence) = loaded("maps-hull", &sequence([32, 24], 4, 2, 0, layers));
    // Column 0 came from x = 0.25: inside the picture, so status 0, but left of the first centre.
    assert!((0..24).all(|y| sequence.truth[1].status[y * 32] == status::VALID));
    let out = outputs(&dataset, &sequence, |t, _, v| v + 0.1 * t as f32);
    let (_, dir) = scored(&dataset, "s", &out, &["--window", "4"]);
    for t in 1..4 {
        let valid = mask(&dir, t);
        let residual = map(&dir, "residual", t);
        for i in 0..32 * 24 {
            let inside = i % 32 != 0;
            assert_eq!(valid[i], u8::from(inside), "frame {t}, pixel {i}");
            let want = if inside { 0.1 } else { 0.0 };
            assert!(
                (residual[i] - want).abs() <= 1e-6,
                "frame {t}, pixel {i}: residual {}",
                residual[i]
            );
        }
    }
}

/// The names in a folder, sorted.
fn names(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    names
}

/// The names of the frame maps of `frames` frames, and the two shimmer files.
fn map_names(frames: usize, shimmer: bool) -> Vec<String> {
    let mut names = Vec::new();
    for kind in ["error", "residual", "valid"] {
        names.extend((0..frames).map(|t| format!("{kind}_{t:04}.npy")));
    }
    if shimmer {
        names.extend(["shimmer.npy", "shimmer_valid.npy"].map(String::from));
    }
    names.sort();
    names
}

#[test]
fn a_sequence_shorter_than_the_window_has_no_shimmer_files() {
    let (dataset, sequence) = loaded("maps-short", &tiny());
    let out = offset(&dataset, &sequence);
    let (report, dir) = scored(&dataset, "disk", &out, &[]);
    assert_eq!(report.shimmer_rms, None);
    assert_eq!(names(&dir), map_names(4, false));
}

#[test]
fn the_files_have_the_names_types_and_shapes_of_the_spec() {
    let (dataset, sequence) = loaded("maps-shapes", &tiny());
    let (_, dir) = scored(&dataset, "disk", &offset(&dataset, &sequence), &CHECKER);
    assert_eq!(names(&dir), map_names(4, true));
    for name in names(&dir) {
        let array = Npy::read(&dir.join(&name)).unwrap();
        assert_eq!(array.shape, [24, 32], "{name}");
        let is_mask = name.starts_with("valid") || name == "shimmer_valid.npy";
        match array.data {
            NpyData::U8(_) => assert!(is_mask, "{name} is |u1"),
            NpyData::F32(_) => assert!(!is_mask, "{name} is <f4"),
            NpyData::U16(_) => panic!("{name} is <u2"),
        }
    }
}

/// Every file below `dir`, by its path from `dir` with `/` between the parts.
fn tree(dir: &Path) -> BTreeMap<String, Vec<u8>> {
    let mut files = BTreeMap::new();
    let mut folders = vec![(dir.to_path_buf(), String::new())];
    while let Some((folder, prefix)) = folders.pop() {
        for entry in std::fs::read_dir(folder).unwrap() {
            let entry = entry.unwrap();
            let name = prefix.clone() + &entry.file_name().into_string().unwrap();
            if entry.path().is_dir() {
                folders.push((entry.path(), name + "/"));
            } else {
                files.insert(name, std::fs::read(entry.path()).unwrap());
            }
        }
    }
    files
}

/// `tiny()` with its sequence twice, as `first` and `second`.
fn two_clips() -> Value {
    let mut recipe = tiny();
    let mut first = recipe["sequences"][0].clone();
    first["id"] = "first".into();
    let mut second = first.clone();
    second["id"] = "second".into();
    recipe["sequences"] = json!([first, second]);
    recipe
}

/// `run` or `suite` on `dataset` into `out` with the small checker and `more`.
fn harness_args<'a>(
    command: &'a str,
    dataset: &'a Path,
    out: &'a Path,
    more: &[&'a str],
) -> Vec<&'a str> {
    let mut args = vec![command, "--dataset", text(dataset), "--out", text(out)];
    if command == "run" {
        args.extend(["--sequence", "first"]);
    }
    args.extend(CHECKER);
    args.extend(more);
    args
}

/// The maps that `temporal --maps` makes of the frames of a run folder.
fn maps_of(dataset: &Path, id: &str, run: &Path, to: &Path) -> BTreeMap<String, Vec<u8>> {
    let frames = run.join("out");
    let mut args = temporal_args(dataset, id, &frames);
    args.extend(["--maps", text(to)]);
    args.extend(CHECKER);
    assert_eq!(gtbench(&args), (0, String::new()));
    tree(to)
}

#[test]
fn run_and_suite_write_what_temporal_writes() {
    let dataset = written("maps-same", &two_clips());
    let (run, suite) = (
        dataset.with_file_name("run"),
        dataset.with_file_name("suite"),
    );
    let builtin = ["--builtin", "bilinear", "--maps"];
    let mut args = harness_args("run", &dataset, &run, &builtin);
    args.extend(["--repeats", "2"]);
    assert_eq!(gtbench(&args), (0, String::new()));
    let args = harness_args("suite", &dataset, &suite, &builtin);
    assert_eq!(gtbench(&args), (0, String::new()));
    for (what, id, folder) in [
        ("run", "first", run),
        ("first", "first", suite.join("first")),
        ("second", "second", suite.join("second")),
    ] {
        let to = dataset.with_file_name(format!("temporal-{what}"));
        let want = maps_of(&dataset, id, &folder, &to);
        assert_eq!(want.keys().cloned().collect::<Vec<_>>(), map_names(4, true));
        // Two repeats leave one set of maps.
        assert_eq!(tree(&folder.join("maps")), want, "{what}");
    }
}

/// What a command printed, without the times it measured, and every file it made.
/// `run.json` is compared without its times too.
fn made(args: &[&str], root: &Path) -> (String, BTreeMap<String, Vec<u8>>) {
    let output = tool(args).output().unwrap();
    assert_eq!(output.status.code(), Some(0), "{args:?}");
    let printed = String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .filter(|line| !line.starts_with("wall time "))
        .collect::<Vec<_>>()
        .join("\n");
    let mut files = tree(root);
    for (name, bytes) in &mut files {
        if name.ends_with("run.json") {
            let mut record: Value = serde_json::from_slice(bytes).unwrap();
            let time = record["wall_time"].as_object_mut().unwrap();
            assert!(time.remove("repeats_ms").is_some());
            *bytes = record.to_string().into_bytes();
        }
    }
    (printed, files)
}

fn is_map(name: &str) -> bool {
    name.split('/').any(|part| part == "maps")
}

#[test]
fn nothing_changes_without_the_flag() {
    let (dataset, sequence) = loaded("maps-unchanged", &two_clips());
    let frames = offset(&dataset, &sequence);
    // job.json and run.json hold paths, so both ways write to the same place.
    let root = dataset.with_file_name("made");
    let (report, heat, maps) = (
        root.join("report.json"),
        root.join("heat"),
        root.join("maps"),
    );
    let builtin = ["--builtin", "bilinear"];
    let mut temporal = temporal_args(&dataset, "first", &frames);
    temporal.extend(["--report", text(&report), "--heatmaps", text(&heat)]);
    temporal.extend(CHECKER);
    for (args, flag) in [
        (
            harness_args("run", &dataset, &root, &builtin),
            vec!["--maps"],
        ),
        (
            harness_args("suite", &dataset, &root, &builtin),
            vec!["--maps"],
        ),
        (temporal, vec!["--maps", text(&maps)]),
    ] {
        // Empty again, which `run` and `suite` accept as a new folder.
        let fresh = || {
            if root.exists() {
                std::fs::remove_dir_all(&root).unwrap();
            }
            std::fs::create_dir(&root).unwrap();
        };
        fresh();
        let without = made(&args, &root);
        assert!(!without.1.keys().any(|name| is_map(name)), "{args:?}");
        assert!(!maps.exists(), "{args:?}");
        fresh();
        let mut with = args.clone();
        with.extend(flag);
        let (printed, mut files) = made(&with, &root);
        assert!(files.keys().any(|name| is_map(name)), "{with:?}");
        files.retain(|name, _| !is_map(name));
        assert_eq!(printed, without.0, "{args:?}");
        assert_eq!(files, without.1, "{args:?}");
    }
}

#[test]
fn a_filled_folder_for_maps_is_refused_before_anything_is_written() {
    let (dataset, sequence) = loaded("maps-filled", &tiny());
    let frames = offset(&dataset, &sequence);
    let dir = dataset.with_file_name("maps");
    let (report, heat) = (
        dataset.with_file_name("report.json"),
        dataset.with_file_name("heat"),
    );
    std::fs::create_dir(&dir).unwrap();
    std::fs::write(dir.join("mine.txt"), "keep").unwrap();
    let mut args = temporal_args(&dataset, "disk", &frames);
    args.extend(["--report", text(&report), "--heatmaps", text(&heat)]);
    args.extend(["--maps", text(&dir)]);
    let (code, message) = gtbench(&args);
    assert_eq!(code, 2, "{message}");
    assert_eq!(message.lines().count(), 1, "{message}");
    assert!(
        message.contains(text(&dir)) && message.contains("not empty"),
        "{message}"
    );
    assert!(!report.exists() && !heat.exists());
    assert_eq!(names(&dir), ["mine.txt"]);
    assert_eq!(
        std::fs::read_to_string(dir.join("mine.txt")).unwrap(),
        "keep"
    );

    let empty = dataset.with_file_name("empty");
    std::fs::create_dir(&empty).unwrap();
    for dir in [
        empty,
        dataset.with_file_name("not").join("yet").join("there"),
    ] {
        let mut args = temporal_args(&dataset, "disk", &frames);
        args.extend(["--maps", text(&dir)]);
        assert_eq!(gtbench(&args), (0, String::new()));
        assert_eq!(names(&dir), map_names(4, false));
    }
}

#[test]
fn wrong_use_of_the_flag_is_refused_and_writes_nothing() {
    let (dataset, sequence) = loaded("maps-usage", &tiny());
    let frames = offset(&dataset, &sequence);
    let (out, dir, report) = (
        dataset.with_file_name("run"),
        dataset.with_file_name("maps"),
        dataset.with_file_name("report.json"),
    );
    let (d, o) = (text(&dataset), text(&out));
    let run = vec![
        "run",
        "--dataset",
        d,
        "--sequence",
        "disk",
        "--builtin",
        "nearest",
        "--out",
        o,
        "--maps",
        text(&dir),
    ];
    let suite = vec![
        "suite",
        "--dataset",
        d,
        "--builtin",
        "nearest",
        "--out",
        o,
        "--maps",
        text(&dir),
    ];
    let mut last = temporal_args(&dataset, "disk", &frames);
    last.extend(["--report", text(&report), "--maps"]);
    let mut before = temporal_args(&dataset, "disk", &frames);
    before.extend(["--maps", "--report", text(&report)]);
    for (args, part) in [
        (run, "unexpected argument"),
        (suite, "unexpected argument"),
        (last, "--maps needs a value"),
        (before, "--maps needs a value"),
    ] {
        let (code, message) = gtbench(&args);
        assert_eq!(code, 2, "{args:?}: {message}");
        assert!(message.contains(part), "{part} is not in: {message}");
        assert!(
            !out.exists() && !dir.exists() && !report.exists(),
            "{args:?}"
        );
    }
    let help = String::from_utf8(tool(&["help"]).output().unwrap().stdout).unwrap();
    for command in ["temporal", "run", "suite"] {
        let start = format!("  gtbench {command} ");
        let line = help.lines().find(|l| l.starts_with(&start)).unwrap();
        assert!(line.contains("[--maps"), "{line}");
    }
}

/// The outside system of `spoiled`: `nearest`, then one thing wrong. This test program
/// starts itself for it, so the tests need no shell and run on Windows too.
#[test]
#[ignore = "started by spoiled, not a test of its own"]
fn outside_system() {
    let args: Vec<String> = std::env::args().collect();
    // Without a job somebody ran the ignored tests by hand.
    let [.., fault, flag, job] = args.as_slice() else {
        return;
    };
    if flag != "--job" {
        return;
    }
    assert_eq!(gtbench(&["sut", "nearest", "--job", job]).0, 0);
    let job = Path::new(job);
    let out = job.with_file_name("out");
    match fault.as_str() {
        "nan" => {
            let mut broken = Image::new(32, 24, 3, Transfer::Linear);
            broken.set(7, 5, 1, f32::NAN);
            Npy::from_image(&broken)
                .write(&out.join(frame_file(3)))
                .unwrap();
        }
        "skip-frame-2-of-second" => {
            let text = std::fs::read_to_string(job).unwrap();
            if serde_json::from_str::<Value>(&text).unwrap()["sequence"] == "second" {
                std::fs::remove_file(out.join(frame_file(2))).unwrap();
            }
        }
        // A file where the folder of maps has to go, so that the maps cannot be written.
        "no-room-for-maps" => std::fs::write(job.with_file_name("maps"), "in the way").unwrap(),
        "own-maps" => {
            let own = job.with_file_name("maps");
            std::fs::create_dir(&own).unwrap();
            std::fs::write(own.join("shimmer.npy"), "mine").unwrap();
        }
        other => panic!("no such fault: {other}"),
    }
}

/// `run` or `suite` with `--maps` and `outside_system` in the way of `fault`.
fn spoiled(command: &str, dataset: &Path, out: &Path, fault: &str) -> (i32, String) {
    let program = std::env::current_exe().unwrap();
    // The test runner reads everything after `--` as more test names, and none has these.
    let sut = format!(
        "{} --exact --ignored outside_system -- {fault}",
        text(&program)
    );
    gtbench(&harness_args(
        command,
        dataset,
        out,
        &["--sut", &sut, "--maps"],
    ))
}

#[test]
fn a_failed_check_leaves_no_maps() {
    let (dataset, sequence) = loaded("maps-failed", &two_clips());
    let frames = offset(&dataset, &sequence);
    std::fs::remove_file(frames.join(frame_file(2))).unwrap();
    let (dir, report, heat) = (
        dataset.with_file_name("maps"),
        dataset.with_file_name("report.json"),
        dataset.with_file_name("heat"),
    );
    let mut args = temporal_args(&dataset, "first", &frames);
    args.extend(["--report", text(&report), "--heatmaps", text(&heat)]);
    args.extend(["--maps", text(&dir)]);
    let (code, message) = gtbench(&args);
    assert_eq!(code, 1, "{message}");
    assert!(!dir.exists() && !report.exists() && !heat.exists());

    let run = dataset.with_file_name("run");
    let (code, message) = spoiled("run", &dataset, &run, "nan");
    assert_eq!(code, 1, "{message}");
    assert!(run.is_dir());
    assert!(!run.join("maps").exists() && !run.join("run.json").exists());

    let suite = dataset.with_file_name("suite");
    let (code, message) = spoiled("suite", &dataset, &suite, "skip-frame-2-of-second");
    assert_eq!(code, 1, "{message}");
    assert!(suite.join("first").join("maps").is_dir());
    assert!(!suite.join("second").join("maps").exists());
    assert!(!suite.join("scores.json").exists());
}

#[test]
fn a_record_never_stands_beside_missing_maps() {
    let (dataset, sequence) = loaded("maps-order", &two_clips());
    let run = dataset.with_file_name("run");
    let (code, message) = spoiled("run", &dataset, &run, "no-room-for-maps");
    assert_eq!(code, 2, "{message}");
    assert!(message.contains("maps"), "{message}");
    assert!(!run.join("run.json").exists());

    // For `temporal` a folder below a file cannot be made. Unix refuses it at the first
    // check, Windows only when the maps are written; neither may leave a report.
    let frames = offset(&dataset, &sequence);
    let file = dataset.with_file_name("a-file");
    std::fs::write(&file, "in the way").unwrap();
    let report = dataset.with_file_name("report.json");
    let dir = file.join("maps");
    let mut args = temporal_args(&dataset, "first", &frames);
    args.extend(["--report", text(&report), "--maps", text(&dir)]);
    let (code, message) = gtbench(&args);
    assert_eq!(code, 2, "{message}");
    assert!(!report.exists());
}

// A link to nowhere passes the check for an empty folder and fails at the first map.
#[cfg(unix)]
#[test]
fn temporal_writes_its_maps_before_the_report() {
    let (dataset, sequence) = loaded("maps-link", &tiny());
    let frames = offset(&dataset, &sequence);
    let (dir, report) = (
        dataset.with_file_name("link"),
        dataset.with_file_name("report.json"),
    );
    std::os::unix::fs::symlink("nowhere", &dir).unwrap();
    let mut args = temporal_args(&dataset, "disk", &frames);
    args.extend(["--report", text(&report), "--maps", text(&dir)]);
    let (code, message) = gtbench(&args);
    assert_eq!(code, 2, "{message}");
    assert!(message.contains("error_0000.npy"), "{message}");
    assert!(!report.exists());
}

#[test]
fn maps_do_not_mix_with_files_of_the_system_under_test() {
    let dataset = written("maps-mixed", &two_clips());
    let run = dataset.with_file_name("run");
    let (code, message) = spoiled("run", &dataset, &run, "own-maps");
    assert_eq!(code, 2, "{message}");
    assert!(message.contains("not empty"), "{message}");
    assert_eq!(names(&run.join("maps")), ["shimmer.npy"]);
    assert!(!run.join("run.json").exists());
}

// What a script does with an unset variable. The tool starts in a folder of its own.
#[test]
fn an_empty_folder_name_is_refused() {
    let (dataset, sequence) = loaded("maps-no-name", &tiny());
    let frames = offset(&dataset, &sequence);
    let here = dataset.with_file_name("here");
    std::fs::create_dir(&here).unwrap();
    let recipe = dataset.with_file_name("recipe.json");
    std::fs::write(&recipe, tiny().to_string()).unwrap();
    let temporal = temporal_args(&dataset, "disk", &frames);
    let d = text(&dataset);
    for args in [
        [&temporal[..], &["--maps", ""]].concat(),
        [&temporal[..], &["--heatmaps", ""]].concat(),
        vec!["gen", text(&recipe), "--out", ""],
        vec!["suite", "--dataset", d, "--builtin", "nearest", "--out", ""],
        vec!["export-training", d, "--not-in", d, "--out", ""],
    ] {
        let output = tool(&args).current_dir(&here).output().unwrap();
        let message = String::from_utf8(output.stderr).unwrap();
        assert_eq!(output.status.code(), Some(2), "{args:?}: {message}");
        assert!(message.contains("folder is empty"), "{args:?}: {message}");
        assert!(names(&here).is_empty(), "{args:?}: {:?}", names(&here));
    }
}

#[test]
fn the_report_does_not_depend_on_the_maps() {
    let (dataset, sequence) = loaded("maps-report", &tiny());
    let frames = offset(&dataset, &sequence);
    let (with, _) = scored(&dataset, "disk", &frames, &CHECKER);
    let report = dataset.with_file_name("plain.json");
    let mut args = temporal_args(&dataset, "disk", &frames);
    args.extend(["--report", text(&report)]);
    args.extend(CHECKER);
    assert_eq!(gtbench(&args), (0, String::new()));
    assert_eq!(read_json::<TemporalReport>(&report), with);

    let record = |name: &str, more: &[&str]| {
        let out = folder(&format!("maps-report-{name}"));
        let mut args = vec!["run", "--dataset", text(&dataset), "--sequence", "disk"];
        args.extend(["--builtin", "bilinear", "--out", text(&out)]);
        args.extend(CHECKER);
        args.extend(more);
        assert_eq!(gtbench(&args), (0, String::new()));
        read_json::<RunRecord>(&out.join("run.json")).report
    };
    assert_eq!(record("with", &["--maps"]), record("without", &[]));
}

#[test]
fn a_perfect_output_has_maps_of_zeros() {
    let (dataset, sequence) = loaded("maps-perfect", &tiny());
    let out = outputs(&dataset, &sequence, |_, _, v| v);
    let (report, dir) = scored(&dataset, "disk", &out, &CHECKER);
    assert_eq!(report.psnr_db, None);
    assert_eq!(names(&dir), map_names(4, true));
    for (t, want) in expected_valid(&sequence).iter().enumerate() {
        assert_eq!(&mask(&dir, t), want, "valid_{t:04}");
        for kind in ["error", "residual"] {
            assert!(map(&dir, kind, t).iter().all(|&v| v == 0.0), "{kind} {t}");
        }
    }
    assert!(floats(&dir.join("shimmer.npy")).iter().all(|&v| v == 0.0));
    let followed = bytes(&dir.join("shimmer_valid.npy"));
    assert!(followed.contains(&0) && followed.contains(&1));
    assert!(followed.iter().all(|&v| v <= 1));
}
