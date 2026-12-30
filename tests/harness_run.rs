//! Running systems under test and scoring their frames (SPEC.md sections 9 and 10).

mod dataset_fixture;

use dataset_fixture::{
    disk_layers, folder, frames, gtbench, outcome, plane, sequence, text, tiny, tool, written,
};
use gtbench::cli::split_command;
use gtbench::harness::{
    command_line, find_pilot, frame_file, Label, LoadedSequence, Recorded, RunRecord, WallTime,
};
use gtbench::image::{Image, Transfer};
use gtbench::npy::Npy;
use gtbench::pngio;
use gtbench::temporal::{inject, Injector, TemporalReport};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

const TOOL: &str = env!("CARGO_BIN_EXE_gtbench");

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> T {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// `gtbench run` on the first sequence of `dataset` with more arguments; the run goes to `out`.
fn run(dataset: &Path, id: &str, out: &Path, more: &[&str]) -> (i32, String) {
    let mut args = vec!["run", "--dataset", text(dataset), "--sequence", id];
    args.extend(["--out", text(out)]);
    args.extend(more);
    gtbench(&args)
}

fn successful_run(dataset: &Path, id: &str, out: &Path, more: &[&str]) -> RunRecord {
    assert_eq!(run(dataset, id, out, more), (0, String::new()));
    read_json(&out.join("run.json"))
}

#[test]
fn a_built_in_system_scores_the_same_from_outside() {
    let dataset = written("inside-outside", &tiny());
    let (inside, outside) = (
        dataset.with_file_name("inside"),
        dataset.with_file_name("outside"),
    );
    let a = successful_run(&dataset, "disk", &inside, &["--builtin", "bilinear"]);
    let command = format!("{TOOL} sut bilinear");
    let b = successful_run(&dataset, "disk", &outside, &["--sut", &command]);
    for t in 0..4 {
        let frame = |run: &Path| std::fs::read(run.join("out").join(frame_file(t))).unwrap();
        assert_eq!(frame(&inside), frame(&outside), "frame {t}");
    }
    assert_eq!(a.report, b.report);
    assert!(a.report.value.error_rms.unwrap() > 0.0);
    for record in [a, b] {
        assert_eq!(record.schema, "gtbench.run/1");
        assert_eq!(record.wall_time.label, Label::SingleRun);
        assert_eq!(record.wall_time.repeats_ms.len(), 1);
        assert_eq!(record.wall_time.spread, None);
        assert_eq!(record.card_state.before, Recorded::from(None));
    }
    let raw: Value = read_json(&inside.join("run.json"));
    assert_eq!(raw["wall_time"]["label"], "SINGLE RUN");
}

#[test]
fn three_repeats_are_measured() {
    let dataset = written("repeats", &tiny());
    let out = dataset.with_file_name("run");
    let more = ["--builtin", "nearest", "--repeats", "3"];
    let time = successful_run(&dataset, "disk", &out, &more).wall_time;
    assert_eq!(time.label, Label::Measured);
    assert_eq!(time.repeats_ms.len(), 3);
    assert_eq!(time.spread.unwrap().count, 3);
    let raw: Value = read_json(&out.join("run.json"));
    assert_eq!(raw["wall_time"]["label"], "MEASURED");
}

#[test]
fn a_time_needs_three_repeats_to_count_as_measured() {
    let spread = |times: &[f64]| WallTime::new(times.to_vec(), "x").spread;
    let odd = spread(&[3.0, 1.0, 2.0]).unwrap();
    assert_eq!((odd.min_ms, odd.median_ms, odd.max_ms), (1.0, 2.0, 3.0));
    // Of an even count the median is midway between the two in the middle.
    assert_eq!(spread(&[4.0, 1.0, 2.0, 3.0]).unwrap().median_ms, 2.5);
    assert_eq!(spread(&[1.0, 2.0]), None);
    assert_eq!(WallTime::new(vec![1.0, 2.0], "x").label, Label::SingleRun);
}

#[test]
fn a_job_names_only_what_a_real_upscaler_would_have() {
    let dataset = written("job", &tiny());
    let out = dataset.with_file_name("run");
    successful_run(&dataset, "disk", &out, &["--builtin", "nearest"]);
    let job: Value = read_json(&out.join("job.json"));
    assert_eq!(job["schema"], "gtbench.job/1");
    assert_eq!(job["sequence"], "disk");
    assert_eq!(
        (&job["in_size"], &job["out_size"]),
        (&json!([16, 12]), &json!([32, 24]))
    );
    assert_eq!(job["transfer"], "linear");
    let frames = job["frames"].as_array().unwrap();
    assert_eq!(frames.len(), 4);
    assert_eq!(frames[0]["mv"], Value::Null);
    for (t, frame) in frames.iter().enumerate() {
        let keys: Vec<&String> = frame.as_object().unwrap().keys().collect();
        assert_eq!(keys, ["index", "input", "jitter", "mv"]);
        assert_eq!(frame["index"], t);
        let input = Path::new(frame["input"].as_str().unwrap());
        assert!(input.is_absolute() && input.ends_with(format!("in/000{t}.npy")));
        if t > 0 {
            let mv = Path::new(frame["mv"].as_str().unwrap());
            assert!(mv.is_absolute() && mv.ends_with(format!("truth_in/mv_000{t}.npy")));
        }
    }
}

// The system would be handed a file that is not the dataset's.
#[test]
fn a_changed_input_file_stops_the_run_before_it_starts() {
    for name in [
        "sequences/disk/in/0002.npy",
        "sequences/disk/truth_in/mv_0001.npy",
    ] {
        let dataset = written(&format!("changed-{}", name.len()), &tiny());
        let out = dataset.with_file_name("run");
        let mut bytes = std::fs::read(dataset.join(name)).unwrap();
        *bytes.last_mut().unwrap() ^= 1;
        std::fs::write(dataset.join(name), bytes).unwrap();
        let (code, message) = run(&dataset, "disk", &out, &["--builtin", "nearest"]);
        assert_eq!(code, 2, "{message}");
        assert!(
            message.contains(name) && message.contains("sha256"),
            "{message}"
        );
        assert!(!out.exists(), "nothing was started");
    }
}

// Settings that cannot work are refused before the system runs and before the run folder exists.
#[test]
fn bad_settings_are_refused_before_the_run() {
    let dataset = written("bad-settings", &tiny());
    let out = dataset.with_file_name("run");
    for (more, part) in [
        (["--repeats", "18446744073709551615"], "--repeats"),
        (["--repeats", "0"], "--repeats"),
        (["--window", "1"], "window"),
        (["--max-age", "255"], "max_age"),
        (["--ghost-lags", "0"], "ghost_lags"),
    ] {
        let mut args = vec!["--builtin", "nearest"];
        args.extend(more);
        let (code, message) = run(&dataset, "disk", &out, &args);
        assert_eq!(code, 2, "{more:?}: {message}");
        assert!(message.contains(part), "{part} is not in: {message}");
        assert!(!out.exists(), "{more:?}: nothing was started");
    }
}

// A manifest whose sizes do not describe its frames is the dataset's fault, not the system's.
#[test]
fn a_manifest_with_wrong_sizes_is_refused() {
    let dataset = written("manifest-sizes", &tiny());
    let out = dataset.with_file_name("run");
    let path = dataset.join("manifest.json");
    let original: Value = read_json(&path);
    for (key, size) in [
        ("ref_size", json!([64, 24])),
        ("in_size", json!([0, 12])),
        ("in_size", json!([u64::MAX, 12])),
    ] {
        let mut manifest = original.clone();
        manifest["sequences"][0][key] = size;
        std::fs::write(&path, manifest.to_string()).unwrap();
        let (code, message) = run(&dataset, "disk", &out, &["--builtin", "nearest"]);
        assert_eq!(code, 2, "{message}");
        assert!(message.contains(key), "{key} is not in: {message}");
        assert!(!out.exists(), "nothing was started");
    }
}

#[test]
fn a_job_with_sizes_out_of_range_is_refused() {
    let dataset = written("job-sizes", &tiny());
    let out = dataset.with_file_name("run");
    successful_run(&dataset, "disk", &out, &["--builtin", "nearest"]);
    let mut job: Value = read_json(&out.join("job.json"));
    let path = dataset.with_file_name("job.json");
    for size in [json!([u64::MAX, 1]), json!([0, 12])] {
        job["out_size"] = size;
        std::fs::write(&path, job.to_string()).unwrap();
        let (code, message) = gtbench(&["sut", "nearest", "--job", text(&path)]);
        assert_eq!(code, 2, "{message}");
        assert!(message.contains("out_size"), "{message}");
    }
}

/// The outside system of `faulty_run`: works like `nearest`, then spoils its own output.
/// This test program starts itself for it, so the tests need no shell and run on Windows too.
#[test]
#[ignore = "started by faulty_run, not a test of its own"]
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
    let out = Path::new(job).with_file_name("out");
    let save = |t: u32, img: &Image| {
        Npy::from_image(img)
            .write(&out.join(frame_file(t)))
            .unwrap()
    };
    match fault.as_str() {
        "no-fault" => {}
        "missing-frame" => std::fs::remove_file(out.join(frame_file(2))).unwrap(),
        "wrong-shape" => save(1, &Image::new(16, 12, 3, Transfer::Linear)),
        "nan" => {
            let mut broken = Image::new(32, 24, 3, Transfer::Linear);
            broken.set(7, 5, 1, f32::NAN);
            save(3, &broken);
        }
        "exit-code" => std::process::exit(3),
        "no-result" => std::fs::remove_file(out.join("result.json")).unwrap(),
        "short-times" => {
            let result = json!({ "schema": "gtbench.result/1", "frame_ms": [1, 2] });
            std::fs::write(out.join("result.json"), result.to_string()).unwrap();
        }
        other => panic!("no such fault: {other}"),
    }
}

/// `gtbench run` with `outside_system` and one of its faults.
fn faulty_run(fault: &str) -> (i32, String) {
    let dataset = written(fault, &tiny());
    let out = dataset.with_file_name("run");
    let program = std::env::current_exe().unwrap();
    // The test runner reads everything after `--` as more test names, and none has these.
    let command = format!(
        "{} --exact --ignored outside_system -- {fault}",
        text(&program)
    );
    run(&dataset, "disk", &out, &["--sut", &command])
}

fn assert_refused((code, message): (i32, String), parts: &[&str]) {
    assert_eq!(code, 1, "{message}");
    assert_eq!(message.lines().count(), 1, "{message}");
    for part in parts {
        assert!(message.contains(part), "{part} is not in: {message}");
    }
}

#[test]
fn the_outside_system_without_a_fault_is_accepted() {
    assert_eq!(faulty_run("no-fault"), (0, String::new()));
}

#[test]
fn a_missing_frame_is_refused() {
    let run = faulty_run("missing-frame");
    assert_refused(run, &["frame 2", "0002.npy", "missing"]);
}

#[test]
fn a_frame_of_the_wrong_shape_is_refused() {
    let run = faulty_run("wrong-shape");
    assert_refused(run, &["frame 1", "0001.npy", "(12, 16, 3)", "(24, 32, 3)"]);
}

#[test]
fn a_frame_with_a_nan_is_refused() {
    let run = faulty_run("nan");
    assert_refused(run, &["frame 3", "0003.npy", "x 7, y 5", "NaN"]);
}

#[test]
fn a_failing_command_is_refused() {
    let run = faulty_run("exit-code");
    // Unix says "exit status: 3", Windows "exit code: 3".
    assert_refused(run, &["outside_system", ": 3)", "system.log"]);
}

#[test]
fn a_missing_or_wrong_result_file_is_refused() {
    let run = faulty_run("no-result");
    assert_refused(run, &["result.json"]);
    assert_refused(faulty_run("short-times"), &["frame_ms", "2", "4"]);
}

#[test]
fn a_command_is_split_at_spaces_outside_quotes() {
    let windows = r"C:\My Tools\up.exe";
    for (text, words) in [
        ("up --fast  -n\t3", vec!["up", "--fast", "-n", "3"]),
        (
            "'C:/My Tools/up.exe' --fast",
            vec!["C:/My Tools/up.exe", "--fast"],
        ),
        (&format!("\"{windows}\""), vec![windows]),
        (
            "up --net='my net.bin' x",
            vec!["up", "--net=my net.bin", "x"],
        ),
        // The same mark twice stands for one, and the other mark for itself.
        (r#"'it''s' "a 'b'" "c""d""#, vec!["it's", "a 'b'", "c\"d"]),
        ("up '' x", vec!["up", "", "x"]),
        ("  ", vec![]),
    ] {
        assert_eq!(split_command("--sut", text).unwrap(), words, "{text}");
    }
    for text in ["'C:/My Tools/up.exe", "up \"a b' c", "up '''"] {
        let e = split_command("--sut", text).unwrap_err();
        assert!(e.0.starts_with("--sut: "), "{e}");
    }
}

#[test]
fn a_program_in_a_folder_with_a_space_runs() {
    let dataset = written("My Tools", &tiny());
    let program = dataset.with_file_name("up scaler.exe");
    std::fs::copy(TOOL, &program).unwrap();
    let command = format!("'{}' sut nearest", text(&program));
    successful_run(
        &dataset,
        "disk",
        &dataset.with_file_name("run"),
        &["--sut", &command],
    );
    let out = dataset.with_file_name("time");
    let mut args = vec!["time", "--dataset", text(&dataset), "--sequence", "disk"];
    args.extend(["--out", text(&out), "--rounds", "1"]);
    args.extend(["--a", &command, "--b", &command]);
    assert_eq!(gtbench(&args), (0, String::new()));
}

#[test]
fn a_card_run_without_pilot_is_refused() {
    let dataset = written("no-pilot", &tiny());
    let out = dataset.with_file_name("run");
    let command = format!("{TOOL} sut nearest");
    let output = tool(&["run", "--dataset", text(&dataset), "--sequence", "disk"])
        .args(["--out", text(&out), "--gpu", "--sut", &command])
        .env("PATH", "")
        .output()
        .unwrap();
    let (code, message) = outcome(output);
    assert_eq!(code, 2, "{message}");
    assert!(message.contains("pilot"), "{message}");
    assert!(!out.exists(), "nothing was started");
}

// Checks the command that would be started, and starts nothing.
#[test]
fn a_card_run_goes_through_pilot() {
    let dir = folder("pilot-path");
    let pilot = dir.join("pilot");
    std::fs::write(&pilot, "not a program").unwrap();
    assert_eq!(find_pilot(Some(dir.as_os_str())), Ok(pilot.clone()));
    let argv = ["up", "--fast"].map(String::from);
    let full = command_line(&argv, Some(&pilot), None, Path::new("/r/job.json"));
    let expected = format!(
        "{} run --gpu --name gtbench.sut -- up --fast --job /r/job.json",
        text(&pilot)
    );
    assert_eq!(full.join(" "), expected);
    let plain = command_line(&argv, None, None, Path::new("/r/job.json"));
    assert_eq!(plain, ["up", "--fast", "--job", "/r/job.json"]);
}

/// Writes frames for `gtbench temporal`; `transfer` goes into a result file, `None` writes no such file.
fn write_outputs(dir: &Path, frames: &[Image], transfer: Option<&str>) {
    std::fs::create_dir_all(dir).unwrap();
    for (t, frame) in frames.iter().enumerate() {
        let path = dir.join(frame_file(t as u32));
        Npy::from_image(frame).write(&path).unwrap();
    }
    if let Some(transfer) = transfer {
        let result = json!({ "schema": "gtbench.result/1", "transfer": transfer });
        std::fs::write(dir.join("result.json"), result.to_string()).unwrap();
    }
}

/// The report of `gtbench temporal` on sequence `s`; heatmaps go to `heat` beside the outputs.
fn temporal(dataset: &Path, outputs: &Path) -> TemporalReport {
    let report = outputs.with_file_name("report.json");
    let done = gtbench(&[
        "temporal",
        "--dataset",
        text(dataset),
        "--sequence",
        "s",
        "--outputs",
        text(outputs),
        "--report",
        text(&report),
        "--heatmaps",
        text(&outputs.with_file_name("heat")),
    ]);
    assert_eq!(done, (0, String::new()));
    read_json(&report)
}

#[test]
fn the_reference_itself_has_no_error() {
    let recipe = sequence([32, 24], 10, 4, 0, disk_layers([8, 12], 6));
    let dataset = written("ideal", &recipe);
    let outputs = dataset.with_file_name("outputs");
    write_outputs(&outputs, &frames(&dataset, "ref"), None);
    let r = temporal(&dataset, &outputs);
    let zero = Some(0.0);
    assert_eq!((r.error_rms, r.residual_rms), (zero, zero));
    assert_eq!((r.shimmer_rms, r.flicker_rms), (zero, zero));
    assert_eq!(r.ghost_weight, zero);
    assert!(r.age_curve.iter().flatten().all(|&e| e == 0.0));
    assert!(r.age_curve.iter().flatten().count() > 0);
    assert_eq!(r.ssim, Some(1.0));
}

/// 12 frames of a 64 x 48 still scene, and a run of the shimmer injector on them.
fn shimmer_report(name: &str, sigma: f64) -> (PathBuf, TemporalReport) {
    let texture = json!({
        "kind": "value_noise", "cell": 4, "seed": 9, "lo": 0.2, "hi": 0.7
    });
    let dataset = written(name, &sequence([64, 48], 12, 2, 0, plane(texture)));
    let loaded = LoadedSequence::read(&dataset, "s").unwrap();
    let injector = Injector::Shimmer { sigma };
    let noisy = inject(&injector, &loaded.reference, &loaded.truth, 11).unwrap();
    let outputs = dataset.with_file_name("outputs");
    write_outputs(&outputs, &noisy, Some("srgb"));
    let report = temporal(&dataset, &outputs);
    (outputs, report)
}

/// Three independent channels weighed by luma keep
/// `sqrt(0.2126^2 + 0.7152^2 + 0.0722^2)` = 0.7496 of sigma. One standard error
/// of 11 * 3072 samples is `1 / sqrt(2 * 33792)` = 0.385 %, so the limit of
/// 2.4 % is 6.2 of them.
fn check_shimmer(r: &TemporalReport, sigma: f64) -> Result<(), String> {
    let (got, want) = (r.error_rms.unwrap(), 0.7496 * sigma);
    if (got - want).abs() <= 0.024 * want {
        Ok(())
    } else {
        Err(format!("error {got}, expected {want}"))
    }
}

#[test]
fn injected_shimmer_is_read_back_and_drawn() {
    let (outputs, report) = shimmer_report("shimmer", 0.04);
    check_shimmer(&report, 0.04).unwrap();
    let heat = outputs.with_file_name("heat");
    let mut names = vec!["shimmer.png".to_string()];
    for t in 0..12 {
        names.push(format!("error_{t:04}.png"));
        names.push(format!("residual_{t:04}.png"));
    }
    for name in names {
        let map = pngio::read(&heat.join(&name), Transfer::Srgb).unwrap();
        assert_eq!((map.width, map.height), (64, 48), "{name}");
    }
}

#[test]
fn the_shimmer_limit_rejects_five_percent_more() {
    let (_, report) = shimmer_report("shimmer-more", 0.042);
    assert!(check_shimmer(&report, 0.04).is_err());
}

#[test]
fn checker_settings_reach_the_checker() {
    let recipe = sequence([48, 32], 6, 4, 4, disk_layers([12, 16], 8));
    let dataset = written("settings", &recipe);
    let report = |name: &str, more: &[&str]| {
        let mut args = vec!["--builtin", "bilinear"];
        args.extend(more);
        let out = dataset.with_file_name(name);
        successful_run(&dataset, "s", &out, &args).report.value
    };
    let default = report("default", &[]);
    assert_eq!(
        (default.age_curve.len(), default.ghost_weights.len()),
        (17, 4)
    );
    // Six frames are fewer than the default window of 8.
    assert_eq!(default.shimmer_rms, None);
    assert_eq!(report("age", &["--max-age", "2"]).age_curve.len(), 3);
    assert_eq!(
        report("lags", &["--ghost-lags", "2"]).ghost_weights.len(),
        2
    );
    // Powers at 0 and 1 cycles in a window of 3.
    assert_eq!(report("window", &["--window", "3"]).rhythm.len(), 2);
    // No pixel changes by ten times white.
    assert_eq!(report("tau", &["--ghost-tau", "10"]).ghost_weight, None);
}
