//! One system on every sequence of a dataset, and the score file (SPEC.md sections 9.1 and 10).

mod dataset_fixture;

use dataset_fixture::{disk_layers, gtbench, outcome, picture, text, tiny, tool, written};
use gtbench::harness::{frame_file, Job, RunRecord, System};
use gtbench::image::Transfer;
use gtbench::npy::Npy;
use gtbench::sha256;
use gtbench::suite::{Scores, SCORES_FILE, SCORES_SCHEMA};
use gtbench::temporal::TemporalOptions;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::Command;

/// Small enough to be quick: 6 frames of 24 x 18 pixels, and a window that fits.
const CHECKER: [&str; 6] = ["--window", "4", "--ghost-lags", "2", "--max-age", "3"];

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> T {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// A recipe of one disk clip per id; the disks start in different places.
fn small_recipe(ids: &[&str]) -> Value {
    let sequences: Vec<Value> = ids
        .iter()
        .enumerate()
        .map(|(i, id)| {
            json!({
                "id": id,
                "scene": {
                    "width": 24,
                    "height": 18,
                    "layers": disk_layers([6 + 2 * i as i32, 9], 5)
                },
                "frames": 6,
                "ref_samples": 4,
                "in_width": 12,
                "in_height": 9,
                "jitter_period": 4,
                "input_ops": []
            })
        })
        .collect();
    json!({ "schema": "gtbench.recipe/1", "seed": "0x5", "sequences": sequences })
}

/// The dataset of two clips, `first` and `second`, in that order.
fn two_clips(name: &str) -> PathBuf {
    written(name, &small_recipe(&["first", "second"]))
}

/// `gtbench suite` with the small checker and `more`; not started yet.
fn suite_tool(dataset: &Path, out: &Path, more: &[&str]) -> Command {
    let mut command = tool(&["suite", "--dataset", text(dataset), "--out", text(out)]);
    command.args(CHECKER).args(more);
    command
}

fn suite(dataset: &Path, out: &Path, more: &[&str]) -> (i32, String) {
    outcome(suite_tool(dataset, out, more).output().unwrap())
}

/// `gtbench run` of one sequence with the small checker.
fn run(dataset: &Path, id: &str, out: &Path, more: &[&str]) -> (i32, String) {
    let mut args = vec!["run", "--dataset", text(dataset), "--sequence", id];
    args.extend(["--out", text(out)]);
    args.extend(CHECKER);
    args.extend(more);
    gtbench(&args)
}

/// The suite with this test program as the outside system, in the way of `mode`.
fn outside_suite(dataset: &Path, out: &Path, mode: &str) -> (i32, String) {
    let program = std::env::current_exe().unwrap();
    // The test runner reads everything after `--` as more test names, and none has these.
    let command = format!(
        "{} --exact --ignored outside_system -- {mode}",
        text(&program)
    );
    suite(dataset, out, &["--sut", &command])
}

/// The outside system of `outside_suite`. It writes frames made from the dataset's own
/// reference frames, the way `mode` says. This test program starts itself for it, so the
/// tests need no shell and run on Windows too.
#[test]
#[ignore = "started by outside_suite, not a test of its own"]
fn outside_system() {
    let args: Vec<String> = std::env::args().collect();
    // Without a job somebody ran the ignored tests by hand.
    let [.., mode, flag, job] = args.as_slice() else {
        return;
    };
    if flag != "--job" {
        return;
    }
    let job = Job::read(Path::new(job)).unwrap();
    // .../<dataset>/sequences/<id>/in/0000.npy
    let dataset = job.frames[0].input.ancestors().nth(4).unwrap();
    let reference = dataset
        .join("sequences")
        .join(job.sequence.as_str())
        .join("ref");
    let transfer = if mode == "display-plus" {
        "srgb"
    } else {
        "linear"
    };
    for frame in &job.frames {
        let name = frame_file(frame.index);
        let from = reference.join(&name);
        let to = job.out_dir.join(&name);
        match mode.as_str() {
            "reference" => {
                std::fs::copy(&from, &to).unwrap();
            }
            "display-plus" => {
                let shifted = picture(&from)
                    .to_transfer(Transfer::Srgb)
                    .map(|_, _, _, v| v + 0.1);
                Npy::from_image(&shifted).write(&to).unwrap();
            }
            "skip-frame-2-of-second" => {
                if job.sequence.as_str() != "second" || frame.index != 2 {
                    std::fs::copy(&from, &to).unwrap();
                }
            }
            other => panic!("no such mode: {other}"),
        }
    }
    let result = json!({ "schema": "gtbench.result/1", "transfer": transfer });
    std::fs::write(job.out_dir.join("result.json"), result.to_string()).unwrap();
}

fn checker() -> TemporalOptions {
    TemporalOptions {
        window: 4,
        ghost_lags: 2,
        ghost_tau: 0.02,
        max_age: 3,
    }
}

#[test]
fn every_entry_is_the_report_of_a_separate_run() {
    let dataset = two_clips("suite-entries");
    let out = dataset.with_file_name("suite");
    let output = suite_tool(&dataset, &out, &["--builtin", "bilinear"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(0));
    assert_eq!(String::from_utf8_lossy(&output.stderr), "");
    let stdout = String::from_utf8(output.stdout).unwrap();
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 3, "{stdout}");
    assert!(lines[0].starts_with("first: error "), "{}", lines[0]);
    assert!(lines[1].starts_with("second: error "), "{}", lines[1]);
    assert_eq!(lines[2], out.join(SCORES_FILE).display().to_string());

    let scores = Scores::read(&out.join(SCORES_FILE)).unwrap();
    assert_eq!(scores.schema, SCORES_SCHEMA);
    assert_eq!(scores.spec, "gtbench.spec/1");
    assert_eq!(
        scores.system,
        System::Builtin {
            name: "bilinear".to_string()
        }
    );
    assert_eq!(scores.checker, checker());
    let manifest = std::fs::read(dataset.join("manifest.json")).unwrap();
    assert_eq!(scores.manifest_sha256, sha256::hex(&manifest));
    let ids: Vec<String> = scores.sequences.keys().map(|id| id.to_string()).collect();
    assert_eq!(ids, ["first", "second"]);
    for (id, report) in &scores.sequences {
        let alone = dataset.with_file_name(format!("run-{id}"));
        let more = ["--builtin", "bilinear"];
        assert_eq!(
            run(&dataset, id.as_str(), &alone, &more),
            (0, String::new())
        );
        let record: RunRecord = read_json(&alone.join("run.json"));
        assert_eq!(report, &record.report.value, "sequence {id}");
        // The folder of each sequence is a run folder like any other.
        assert!(out.join(id.as_str()).join("run.json").is_file());
    }
}

// The same frames give the same bytes: no time, no output path, no folder name.
#[test]
fn the_same_suite_into_two_folders_gives_the_same_bytes() {
    let dataset = two_clips("suite-bytes");
    let (one, two) = (
        dataset.with_file_name("suite-one"),
        dataset.with_file_name("suite-two"),
    );
    for out in [&one, &two] {
        let done = suite(&dataset, out, &["--builtin", "accumulate:0.5:clamp"]);
        assert_eq!(done, (0, String::new()));
    }
    let first = std::fs::read(one.join(SCORES_FILE)).unwrap();
    let second = std::fs::read(two.join(SCORES_FILE)).unwrap();
    assert_eq!(first, second);
    let text = String::from_utf8(first).unwrap();
    assert!(text.ends_with("}\n"), "one final newline");
    for absent in ["wall_time", "_ms", "suite-one", "suite-two", "out_dir"] {
        assert!(!text.contains(absent), "{absent} is in the score file");
    }
}

// Every frame equals its reference: no error of any kind, an infinite PSNR that JSON writes
// as null, and a perfect SSIM.
#[test]
fn the_reference_itself_scores_perfectly() {
    let dataset = two_clips("suite-ideal");
    let out = dataset.with_file_name("suite");
    assert_eq!(
        outside_suite(&dataset, &out, "reference"),
        (0, String::new())
    );
    let scores = Scores::read(&out.join(SCORES_FILE)).unwrap();
    assert_eq!(scores.sequences.len(), 2);
    let raw: Value = read_json(&out.join(SCORES_FILE));
    for (id, r) in &scores.sequences {
        let zero = Some(0.0);
        assert_eq!((r.error_rms, r.residual_rms), (zero, zero), "{id}");
        assert_eq!((r.shimmer_rms, r.flicker_rms), (zero, zero), "{id}");
        assert_eq!((r.psnr_db, r.ssim), (None, Some(1.0)), "{id}");
        assert!(raw["sequences"][id.as_str()]["psnr_db"].is_null(), "{id}");
    }
}

// Display-encoded frames 0.1 above the reference: an error of 0.1 everywhere, so a PSNR of
// -10 log10(0.1^2) = 20 dB, and nothing changes from frame to frame.
#[test]
fn a_constant_offset_is_read_back_as_that_error() {
    let dataset = two_clips("suite-offset");
    let out = dataset.with_file_name("suite");
    assert_eq!(
        outside_suite(&dataset, &out, "display-plus"),
        (0, String::new())
    );
    let scores = Scores::read(&out.join(SCORES_FILE)).unwrap();
    for (id, r) in &scores.sequences {
        let near = |what: &str, got: Option<f64>, want: f64, limit: f64| {
            let got = got.unwrap();
            assert!((got - want).abs() <= limit, "{id}: {what} is {got}");
        };
        near("error_rms", r.error_rms, 0.1, 1e-4);
        near("psnr_db", r.psnr_db, 20.0, 1e-4);
        near("flicker_rms", r.flicker_rms, 0.0, 1e-6);
    }
}

// The first failure ends the suite: the message names the sequence, and no score file is made.
#[test]
fn a_missing_frame_ends_the_suite_and_names_the_sequence() {
    let dataset = two_clips("suite-missing");
    let out = dataset.with_file_name("suite");
    let (code, message) = outside_suite(&dataset, &out, "skip-frame-2-of-second");
    assert_eq!(code, 1, "{message}");
    assert_eq!(message.lines().count(), 1, "{message}");
    for part in ["sequence \"second\"", "frame 2", "0002.npy", "missing"] {
        assert!(message.contains(part), "{part} is not in: {message}");
    }
    assert!(!out.join(SCORES_FILE).exists());
    // The first sequence had passed by then.
    assert!(out.join("first").join("run.json").is_file());
}

/// A usage or input error: exit code 2, one line that holds all `parts`, and nothing made at `out`.
fn assert_refused(args: &[&str], parts: &[&str], out: &Path) {
    let (code, message) = gtbench(args);
    assert_eq!(code, 2, "{args:?}: {message}");
    assert_eq!(message.lines().count(), 1, "{message}");
    for part in parts {
        assert!(message.contains(part), "{part} is not in: {message}");
    }
    assert!(!out.exists(), "{args:?}: {} was made", out.display());
}

#[test]
fn wrong_usage_is_refused_and_writes_nothing() {
    let dataset = two_clips("suite-usage");
    let out = dataset.with_file_name("suite");
    let (d, o) = (text(&dataset), text(&out));
    let sut = format!("{} sut nearest", env!("CARGO_BIN_EXE_gtbench"));
    let sut = sut.as_str();
    for (args, part) in [
        (
            vec!["suite", "--dataset", d, "--builtin", "nearest"],
            "--out",
        ),
        (vec!["suite", "--dataset", d, "--out", o], "--builtin"),
        (
            vec![
                "suite",
                "--dataset",
                d,
                "--out",
                o,
                "--builtin",
                "nearest",
                "--sut",
                sut,
            ],
            "one of",
        ),
        (
            vec![
                "suite",
                "--dataset",
                d,
                "--out",
                o,
                "--builtin",
                "nearest",
                "--gpu",
            ],
            "--gpu",
        ),
        (
            vec!["suite", "--dataset", d, "--out", o, "--builtin", "sharpest"],
            "\"sharpest\"",
        ),
        (
            vec![
                "suite",
                "--dataset",
                d,
                "--out",
                o,
                "--builtin",
                "nearest",
                "--window",
                "1",
            ],
            "window",
        ),
        (
            vec!["suite", "--out", o, "--builtin", "nearest"],
            "--dataset",
        ),
        (
            vec![
                "suite",
                "--dataset",
                d,
                "--out",
                o,
                "--builtin",
                "nearest",
                "--repeats",
                "3",
            ],
            "--repeats",
        ),
    ] {
        assert_refused(&args, &[part], &out);
    }
}

#[test]
fn a_filled_folder_is_left_alone() {
    let dataset = two_clips("suite-filled");
    let out = dataset.with_file_name("suite");
    std::fs::create_dir(&out).unwrap();
    std::fs::write(out.join("mine.txt"), "keep").unwrap();
    let (code, message) = suite(&dataset, &out, &["--builtin", "nearest"]);
    assert_eq!(code, 2, "{message}");
    assert_eq!(message.lines().count(), 1, "{message}");
    assert!(message.contains(text(&out)) && message.contains("not empty"));
    assert_eq!(std::fs::read_dir(&out).unwrap().count(), 1);
    assert_eq!(
        std::fs::read_to_string(out.join("mine.txt")).unwrap(),
        "keep"
    );
}

#[test]
fn a_dataset_without_sequences_is_an_input_error() {
    let mut recipe = tiny();
    recipe.as_object_mut().unwrap().remove("sequences");
    let dataset = written("suite-none", &recipe);
    let out = dataset.with_file_name("suite");
    let (code, message) = suite(&dataset, &out, &["--builtin", "nearest"]);
    assert_eq!(code, 2, "{message}");
    assert!(message.contains("no sequences"), "{message}");
    assert!(!out.exists());
}

#[test]
fn a_changed_input_file_ends_the_suite_and_names_the_sequence() {
    let dataset = two_clips("suite-changed");
    let out = dataset.with_file_name("suite");
    let name = "sequences/second/in/0002.npy";
    let mut bytes = std::fs::read(dataset.join(name)).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    std::fs::write(dataset.join(name), bytes).unwrap();
    let (code, message) = suite(&dataset, &out, &["--builtin", "nearest"]);
    assert_eq!(code, 2, "{message}");
    assert!(
        message.contains("sequence \"second\"") && message.contains(name),
        "{message}"
    );
    assert!(!out.join(SCORES_FILE).exists());
}

#[test]
fn a_score_file_is_read_strictly() {
    let dataset = two_clips("suite-strict");
    let out = dataset.with_file_name("suite");
    assert_eq!(
        suite(&dataset, &out, &["--builtin", "nearest"]),
        (0, String::new())
    );
    let original: Value = read_json(&out.join(SCORES_FILE));
    let file = dataset.with_file_name("edited.json");
    let read_with = |edit: &dyn Fn(&mut Value)| {
        let mut value = original.clone();
        edit(&mut value);
        std::fs::write(&file, value.to_string()).unwrap();
        Scores::read(&file)
    };
    assert!(read_with(&|_| {}).is_ok());
    let wrong_schema = read_with(&|v| v["schema"] = "gtbench.scores/2".into()).unwrap_err();
    assert!(wrong_schema.0.contains(text(&file)), "{wrong_schema}");
    assert!(wrong_schema.0.contains("schema"), "{wrong_schema}");
    let extra = read_with(&|v| v["bogus"] = 1.into()).unwrap_err();
    assert!(
        extra.0.contains(text(&file)) && extra.0.contains("bogus"),
        "{extra}"
    );
    let inner = read_with(&|v| v["sequences"]["first"]["bogus"] = 1.into()).unwrap_err();
    assert!(inner.0.contains("bogus"), "{inner}");
}
