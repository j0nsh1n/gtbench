//! The time limit, the repeat check, the claim on a card and the reading of it (SPEC.md sections 9, 9.1,
//! 9.4 and 10). Nothing here uses a graphics card: this test program starts itself as the system and the probe.

mod dataset_fixture;

use dataset_fixture::fakes::{
    claimable, fake, hang, journal, kill_while_running, leave_behind, note, reading, wait_for_go,
};
use dataset_fixture::{disk_layers, folder, gtbench, outcome, picture, text, tiny, tool, written};
use gtbench::card::{self, Claim, Gate, Maybe, ReadingSource};
use gtbench::harness::{
    command_line, frame_file, run, Failure, Job, Recorded, RunRequest, System, TimeLimit,
};
use gtbench::npy::Npy;
use gtbench::sha256;
use gtbench::sut::run_builtin;
use gtbench::temporal::TemporalOptions;
use serde_json::{json, Value};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

/// A dataset, and beside it the folder where the fakes keep their notes.
struct Bench {
    dataset: PathBuf,
    dir: PathBuf,
}

impl Bench {
    fn new(name: &str) -> Bench {
        Bench::of(written(name, &tiny()))
    }

    /// Two clips, `first` and `second`, small enough for `CHECKER`.
    fn two_clips(name: &str) -> Bench {
        let sequences: Vec<Value> = ["first", "second"]
            .iter()
            .zip([6, 8])
            .map(|(id, x)| {
                json!({
                    "id": id,
                    "scene": { "width": 24, "height": 18, "layers": disk_layers([x, 9], 5) },
                    "frames": 6,
                    "ref_samples": 4,
                    "in_width": 12,
                    "in_height": 9,
                    "jitter_period": 4,
                    "input_ops": []
                })
            })
            .collect();
        let recipe = json!({ "schema": "gtbench.recipe/1", "seed": "0x5", "sequences": sequences });
        Bench::of(written(name, &recipe))
    }

    fn of(dataset: PathBuf) -> Bench {
        let dir = dataset.parent().unwrap().to_path_buf();
        Bench { dataset, dir }
    }

    fn lock(&self) -> PathBuf {
        self.dir.join("card.lock")
    }

    fn out(&self) -> PathBuf {
        self.dir.join("run")
    }

    fn system(&self, mode: &str) -> String {
        format!("{} {mode} {}", fake("fake_system"), text(&self.dir))
    }

    fn probe(&self) -> String {
        format!("{} {}", fake("fake_probe"), text(&self.dir))
    }

    /// The lines the fakes wrote, in order.
    fn journal(&self) -> Vec<String> {
        journal(&self.dir)
    }

    /// What the probe prints from its `call`th call on.
    fn reply(&self, call: usize, what: impl ToString) {
        let path = self.dir.join(format!("reply-{call}"));
        std::fs::write(path, what.to_string()).unwrap();
    }

    /// `gtbench run` of `disk` with the fake system in `mode` and `more`.
    fn run(&self, mode: &str, more: &[&str]) -> (i32, String) {
        let (system, out) = (self.system(mode), self.out());
        let mut args = vec![
            "run",
            "--dataset",
            text(&self.dataset),
            "--sequence",
            "disk",
        ];
        args.extend(["--out", text(&out), "--sut", &system]);
        args.extend(more);
        gtbench(&args)
    }

    /// `run` as a card run under the claim on `card.lock`, read by the fake probe.
    fn card_run(&self, mode: &str, more: &[&str]) -> (i32, String) {
        let (lock, probe) = (self.lock(), self.probe());
        let mut args = vec!["--gpu", "--card-lock", text(&lock), "--card-probe", &probe];
        args.extend(more);
        self.run(mode, &args)
    }

    /// `gtbench suite` with a checker that fits the two clips.
    fn suite(&self, mode: &str, more: &[&str]) -> (i32, String) {
        let (system, out) = (self.system(mode), self.out());
        let mut args = vec![
            "suite",
            "--dataset",
            text(&self.dataset),
            "--out",
            text(&out),
        ];
        args.extend(CHECKER);
        args.extend(["--sut", &system]);
        args.extend(more);
        gtbench(&args)
    }

    fn run_json(&self) -> Value {
        let file = std::fs::read_to_string(self.out().join("run.json")).unwrap();
        serde_json::from_str(&file).unwrap()
    }
}

const CHECKER: [&str; 6] = ["--window", "4", "--ghost-lags", "2", "--max-age", "3"];

/// The system under test: `nearest`, but for what `mode` says.
#[test]
#[ignore = "started by the tests as a system under test, not a test of its own"]
fn fake_system() {
    let args: Vec<String> = std::env::args().collect();
    // Without a job somebody ran the ignored tests by hand.
    let [.., mode, dir, flag, job] = args.as_slice() else {
        return;
    };
    if flag != "--job" {
        return;
    }
    let dir = Path::new(dir);
    let job = Job::read(Path::new(job)).unwrap();
    let start = note(dir, "system");
    match mode.as_str() {
        "hang" => hang(dir),
        "hang-on-start-2" if start == 2 => hang(dir),
        "hang-on-second" if job.sequence.as_str() == "second" => hang(dir),
        "exit3" => std::process::exit(3),
        "stdin" => {
            let mut bytes = Vec::new();
            std::io::stdin().read_to_end(&mut bytes).unwrap();
            std::fs::write(dir.join("stdin"), bytes.len().to_string()).unwrap();
        }
        "wait-go" => wait_for_go(dir),
        "leave" => leave_behind(dir),
        _ => {}
    }
    run_builtin("nearest", &job).unwrap();
    if (mode == "differ-on-start-1" && start == 1) || (mode == "differ-on-start-3" && start == 3) {
        let path = job.out_dir.join(frame_file(1));
        let mut frame = picture(&path);
        frame.data[0] += 0.5;
        Npy::from_image(&frame).write(&path).unwrap();
    }
}

/// The card probe: prints the reply of this call, or of the last earlier one that has a reply.
#[test]
#[ignore = "started by the tests as a card probe, not a test of its own"]
fn fake_probe() {
    let args: Vec<String> = std::env::args().collect();
    let [.., mark, dir] = args.as_slice() else {
        return;
    };
    if mark != "--" {
        return;
    }
    let dir = Path::new(dir);
    let call = note(dir, "probe");
    if dir.join("hang").exists() {
        hang(dir);
    }
    let reply = (1..=call)
        .rev()
        .find_map(|n| std::fs::read_to_string(dir.join(format!("reply-{n}"))).ok())
        .unwrap_or_else(|| reading(json!(3)).to_string());
    let code = std::fs::read_to_string(dir.join("exit")).map_or(0, |c| c.parse().unwrap());
    // Not print!, which the test runner would keep to itself.
    let mut out = std::io::stdout();
    write!(out, "\n{reply}").unwrap();
    out.flush().unwrap();
    std::process::exit(code);
}

fn assert_one_line(code: i32, expected: i32, message: &str, parts: &[&str]) {
    assert_eq!(code, expected, "{message}");
    assert_eq!(message.lines().count(), 1, "{message}");
    for part in parts {
        assert!(message.contains(part), "{part} is not in: {message}");
    }
}

// Called in this process, so that the look at `alive` comes right after the return.
#[test]
fn the_limit_stops_a_hanging_system() {
    let bench = Bench::new("limit-hang");
    let argv = bench
        .system("hang")
        .split(' ')
        .map(String::from)
        .collect::<Vec<_>>();
    let failure = run(&RunRequest {
        dataset: &bench.dataset,
        sequence: "disk",
        system: System::Command { argv, gpu: false },
        out: &bench.out(),
        repeats: 1,
        checker: TemporalOptions::default(),
        maps: false,
        time_limit: Some("2".parse::<TimeLimit>().unwrap()),
        gate: Gate::Pilot,
        card_probe: None,
        claim: None,
    })
    .unwrap_err();
    let alive = claimable(&bench.dir.join("alive"));
    assert!(bench.dir.join("ready").exists(), "the fake never got ready");
    assert!(alive, "the system was not gone when run returned");
    let Failure::Check(e) = failure else {
        panic!("{failure} is not a failed check");
    };
    assert!(e.0.contains("2 s (--time-limit)"), "{e}");
}

// Such a program would work beside the next repeat or clip, under the same claim.
#[test]
fn a_program_left_behind_fails_the_run() {
    let bench = Bench::new("leftover");
    let (code, message) = bench.run("leave", &[]);
    assert_one_line(code, 1, &message, &["left a program running"]);
    assert!(!bench.out().join("run.json").exists());
}

/// What `leave_behind` starts; its last argument is the folder of the notes.
#[test]
#[ignore = "started by the tests as a program that a system leaves behind"]
fn fake_leftover() {
    dataset_fixture::fakes::leftover();
}

#[test]
fn a_hang_in_a_repeat_fails_the_run() {
    let bench = Bench::new("limit-repeat");
    let more = ["--repeats", "2", "--time-limit", "10"];
    let (code, message) = bench.run("hang-on-start-2", &more);
    assert_one_line(code, 1, &message, &["10 s (--time-limit)"]);
    let out = bench.out();
    assert!(out.join("job.json").exists() && out.join("system.log").exists());
    assert!(!out.join("run.json").exists() && !out.join("heatmaps").exists());
}

#[test]
fn a_system_within_the_limit_runs_as_usual() {
    let bench = Bench::new("limit-large");
    let done = bench.run("ok", &["--time-limit", "86400"]);
    assert_eq!(done, (0, String::new()));
    assert_eq!(bench.run_json()["schema"], "gtbench.run/1");
}

#[test]
fn a_limit_out_of_range_is_a_usage_error() {
    let bench = Bench::new("limit-values");
    for value in ["0", "-1", "1.5", "86401", "86400.001", "nan", "inf", "x"] {
        let (code, message) = bench.run("ok", &["--time-limit", value]);
        assert_one_line(code, 2, &message, &["--time-limit", value]);
        assert!(!bench.out().exists(), "{value}: nothing was started");
    }
    let out = bench.out();
    let (code, message) = gtbench(&[
        "run",
        "--dataset",
        text(&bench.dataset),
        "--sequence",
        "disk",
        "--out",
        text(&out),
        "--builtin",
        "nearest",
        "--time-limit",
        "5",
    ]);
    assert_one_line(code, 2, &message, &["--time-limit"]);
    assert!(!out.exists());
}

#[test]
fn a_hang_in_a_suite_names_the_sequence() {
    let bench = Bench::two_clips("limit-suite");
    let (code, message) = bench.suite("hang-on-second", &["--time-limit", "10"]);
    assert_one_line(code, 1, &message, &["\"second\"", "--time-limit"]);
    assert!(!bench.out().join("scores.json").exists());
}

#[test]
fn equal_repeats_are_the_same_frames() {
    let bench = Bench::new("same");
    assert_eq!(bench.run("ok", &["--repeats", "2"]), (0, String::new()));
    assert_eq!(bench.run_json()["same_frames"], true);
}

#[test]
fn one_different_repeat_is_reported() {
    for mode in ["differ-on-start-1", "differ-on-start-3"] {
        let bench = Bench::new(mode);
        let done = bench.run(mode, &["--repeats", "3"]);
        assert_eq!(done, (0, String::new()), "{mode}");
        assert_eq!(bench.run_json()["same_frames"], false, "{mode}");
    }
}

#[test]
fn one_run_says_nothing_about_repeats() {
    let bench = Bench::new("same-once");
    assert_eq!(bench.run("ok", &["--repeats", "1"]), (0, String::new()));
    assert_eq!(bench.run_json().get("same_frames"), None);
}

#[test]
fn only_an_empty_or_new_file_is_claimed() {
    for (name, content) in [
        ("new", None),
        ("empty", Some("")),
        ("filled", Some("notes")),
    ] {
        let bench = Bench::new(&format!("lock-file-{name}"));
        if let Some(content) = content {
            std::fs::write(bench.lock(), content).unwrap();
        }
        let (code, message) = bench.card_run("ok", &[]);
        if content == Some("notes") {
            assert_one_line(code, 2, &message, &["--card-lock", "not empty"]);
            assert!(!bench.out().exists() && bench.journal().is_empty());
        } else {
            assert_eq!((code, message), (0, String::new()), "{name}");
        }
        let kept = std::fs::read_to_string(bench.lock()).unwrap();
        assert_eq!(kept, content.unwrap_or(""), "{name}");
    }
}

#[cfg(unix)]
#[test]
fn only_an_ordinary_file_is_claimed() {
    // Its length is 0 as well.
    let refused = Claim::take(Path::new("/dev/null")).unwrap_err();
    assert!(refused.0.contains("not an ordinary file"), "{refused}");
}

#[test]
fn a_claimed_card_is_not_waited_for() {
    let bench = Bench::two_clips("lock-held");
    let _held = Claim::take(&bench.lock()).unwrap();
    let (lock, probe) = (bench.lock(), bench.probe());
    let more = ["--gpu", "--card-lock", text(&lock), "--card-probe", &probe];
    let (code, message) = bench.suite("ok", &more);
    assert_one_line(code, 2, &message, &["--card-lock", "another program"]);
    let tiny = Bench::new("lock-held-run");
    let _held = Claim::take(&tiny.lock()).unwrap();
    let (code, message) = tiny.card_run("ok", &[]);
    assert_one_line(code, 2, &message, &["--card-lock", "another program"]);
    for bench in [bench, tiny] {
        assert!(!bench.out().exists() && bench.journal().is_empty());
    }
}

#[test]
fn the_card_is_claimed_around_both_readings() {
    let bench = Bench::new("lock-order");
    assert_eq!(bench.card_run("ok", &[]), (0, String::new()));
    assert_eq!(bench.journal(), ["probe held", "system held", "probe held"]);
}

#[test]
fn the_claim_ends_with_the_run() {
    for (name, mode, more, code) in [
        ("success", "ok", vec![], 0),
        ("exit-code", "exit3", vec![], 1),
        ("timeout", "hang", vec!["--time-limit", "2"], 1),
        ("busy", "ok", vec![], 2),
    ] {
        let bench = Bench::new(&format!("lock-ends-{name}"));
        if name == "busy" {
            bench.reply(1, reading(json!(50)));
        }
        let (found, message) = bench.card_run(mode, &more);
        assert_eq!(found, code, "{name}: {message}");
        assert!(claimable(&bench.lock()), "{name}");
    }
}

#[test]
fn a_killed_harness_leaves_the_claim_to_the_system() {
    let bench = Bench::new("lock-killed");
    let (lock, probe, out) = (bench.lock(), bench.probe(), bench.out());
    let system = bench.system("wait-go");
    let args = [
        "run",
        "--dataset",
        text(&bench.dataset),
        "--sequence",
        "disk",
        "--out",
        text(&out),
        "--sut",
        &system,
        "--gpu",
        "--card-lock",
        text(&lock),
        "--card-probe",
        &probe,
    ];
    kill_while_running(&args, &bench.dir, &lock);
}

#[test]
fn the_system_reads_nothing_from_standard_input() {
    for card in [true, false] {
        let bench = Bench::new(&format!("stdin-{card}"));
        let (lock, probe, out) = (bench.lock(), bench.probe(), bench.out());
        let system = bench.system("stdin");
        let mut command = tool(&[
            "run",
            "--dataset",
            text(&bench.dataset),
            "--sequence",
            "disk",
        ]);
        command.args(["--out", text(&out), "--sut", &system]);
        if card {
            command.args(["--gpu", "--card-lock", text(&lock), "--card-probe", &probe]);
        }
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        // What the harness is given must not reach the system.
        let _ = child.stdin.take().unwrap().write_all(b"not for the system");
        let done = outcome(child.wait_with_output().unwrap());
        assert_eq!(done, (0, String::new()));
        let read = std::fs::read_to_string(bench.dir.join("stdin")).unwrap();
        assert_eq!(read, "0", "card {card}");
    }
}

#[test]
fn a_load_above_ten_or_unknown_is_refused() {
    let bench = Bench::new("load-ten");
    bench.reply(1, reading(json!(10)));
    assert_eq!(bench.card_run("ok", &[]), (0, String::new()));
    for (name, load) in [
        ("just-over", json!(10.001)),
        ("eleven", json!(11)),
        ("unknown", json!("not available")),
    ] {
        let bench = Bench::new(&format!("load-{name}"));
        bench.reply(1, reading(load));
        let (code, message) = bench.card_run("ok", &[]);
        assert_one_line(code, 2, &message, &["load_percent"]);
        assert!(!bench.out().exists(), "{name}: nothing was written");
        assert_eq!(bench.journal(), ["probe held"], "{name}");
    }
}

#[test]
fn a_probe_in_a_folder_with_a_space_is_read() {
    let bench = Bench::new("probe quoted");
    let program = bench.dir.join("card probe.exe");
    std::fs::copy(std::env::current_exe().unwrap(), &program).unwrap();
    let probe = format!(
        "'{}' --exact --ignored fake_probe -- '{}'",
        text(&program),
        text(&bench.dir)
    );
    let lock = bench.lock();
    let more = ["--gpu", "--card-lock", text(&lock), "--card-probe", &probe];
    // The system is a built-in one of the tool, because the folder of the fakes has a space.
    let system = format!("'{}' sut nearest", env!("CARGO_BIN_EXE_gtbench"));
    let out = bench.out();
    let mut args = vec![
        "run",
        "--dataset",
        text(&bench.dataset),
        "--sequence",
        "disk",
    ];
    args.extend(["--out", text(&out), "--sut", &system]);
    args.extend(more);
    assert_eq!(gtbench(&args), (0, String::new()));
    assert_eq!(bench.journal(), ["probe held", "probe held"]);
}

#[test]
fn a_probe_that_gives_no_reading_is_refused() {
    let with = |key: &str, value: Value| {
        let mut r = reading(json!(3));
        r[key] = value;
        r.to_string()
    };
    let mut no_cards = reading(json!(3));
    no_cards.as_object_mut().unwrap().remove("cards");
    let mut no_clock = reading(json!(3));
    no_clock["cards"][0]
        .as_object_mut()
        .unwrap()
        .remove("clock_mhz");
    for (name, reply, part) in [
        ("hello", "hello".to_string(), "the last line"),
        ("nothing", String::new(), "the last line"),
        ("unknown-field", with("fan", json!(1)), "fan"),
        ("no-cards", no_cards.to_string(), "cards"),
        ("no-clock", no_clock.to_string(), "clock_mhz"),
        ("null", with("system", Value::Null), "system"),
        ("schema", with("schema", json!("gtbench.card/2")), "schema"),
        ("load-low", with("load_percent", json!(-1)), "load_percent"),
        (
            "load-high",
            with("load_percent", json!(101)),
            "load_percent",
        ),
        // The harness alone says where a reading is from.
        ("source", with("source", json!("built-in")), "source"),
    ] {
        let bench = Bench::new(&format!("probe-{name}"));
        bench.reply(1, reply);
        let (code, message) = bench.card_run("ok", &[]);
        assert_one_line(code, 2, &message, &["--card-probe", part]);
        assert!(!bench.out().exists(), "{name}: nothing was written");
        assert_eq!(bench.journal(), ["probe held"], "{name}");
    }
    let bench = Bench::new("probe-exit");
    std::fs::write(bench.dir.join("exit"), "3").unwrap();
    let (code, message) = bench.card_run("ok", &[]);
    assert_one_line(code, 2, &message, &["--card-probe", "failed"]);
    assert!(!bench.out().exists());

    let bench = Bench::new("probe-missing");
    let (lock, missing) = (bench.lock(), bench.dir.join("no-such-probe"));
    let more = ["--gpu", "--card-lock", text(&lock)];
    let (code, message) = bench.run(
        "ok",
        &[&more[..], &["--card-probe", text(&missing)]].concat(),
    );
    assert_one_line(code, 2, &message, &["--card-probe", "did not start"]);
    assert!(!bench.out().exists() && bench.journal().is_empty());
}

#[test]
fn a_probe_that_hangs_is_given_up() {
    let bench = Bench::new("probe-hang");
    std::fs::write(bench.dir.join("hang"), "").unwrap();
    let argv: Vec<String> = bench.probe().split(' ').map(String::from).collect();
    let refused = card::probe_reading(&argv, Duration::from_secs(2)).unwrap_err();
    assert!(refused.0.contains("longer than 2 s"), "{refused}");
    assert!(
        bench.dir.join("ready").exists(),
        "the probe never got ready"
    );
    assert!(claimable(&bench.dir.join("alive")), "the probe still runs");
}

#[test]
fn a_value_that_is_not_available_stays_so() {
    let bench = Bench::new("reading-unknown");
    let mut r = reading(json!(3));
    for field in ["clock_mhz", "temperature_c", "power_w"] {
        r["cards"][0][field] = json!("not available");
    }
    bench.reply(1, r);
    assert_eq!(bench.card_run("ok", &[]), (0, String::new()));
    for side in ["before", "after"] {
        let card = &bench.run_json()["card_state"][side]["cards"][0];
        for field in ["clock_mhz", "temperature_c", "power_w"] {
            assert_eq!(card[field], "not available", "{side} {field}");
        }
    }
}

#[test]
fn both_readings_are_recorded_with_their_source() {
    let bench = Bench::new("reading-both");
    for (call, load, temperature) in [(1, 3, 40), (2, 7, 60)] {
        let mut r = reading(json!(load));
        r["cards"][0]["temperature_c"] = json!(temperature);
        bench.reply(call, r);
    }
    assert_eq!(bench.card_run("ok", &[]), (0, String::new()));
    let state = &bench.run_json()["card_state"];
    for (side, load, temperature) in [("before", 3.0, 40.0), ("after", 7.0, 60.0)] {
        let r = &state[side];
        assert_eq!(r["load_percent"], load, "{side}");
        assert_eq!(r["cards"][0]["temperature_c"], temperature, "{side}");
        assert_eq!(r["source"], "probe", "{side}");
    }
}

#[test]
fn a_load_after_the_run_is_only_recorded() {
    let bench = Bench::new("reading-after");
    bench.reply(2, reading(json!(90)));
    assert_eq!(bench.card_run("ok", &[]), (0, String::new()));
    assert_eq!(
        bench.run_json()["card_state"]["after"]["load_percent"],
        90.0
    );
}

#[test]
fn the_load_is_judged_once_before_the_repeats() {
    let bench = Bench::new("reading-repeats");
    bench.reply(1, reading(json!(0)));
    bench.reply(2, reading(json!(90)));
    let done = bench.card_run("ok", &["--repeats", "3"]);
    assert_eq!(done, (0, String::new()));
    let calls = bench.journal();
    assert_eq!(calls.iter().filter(|l| l.starts_with("probe")).count(), 2);
}

#[test]
fn a_suite_holds_one_claim_and_judges_the_load_once() {
    let bench = Bench::two_clips("suite-claim");
    bench.reply(2, reading(json!(90)));
    let (lock, probe) = (bench.lock(), bench.probe());
    let more = ["--gpu", "--card-lock", text(&lock), "--card-probe", &probe];
    assert_eq!(bench.suite("ok", &more), (0, String::new()));
    let one = ["probe held", "system held", "probe held"];
    assert_eq!(bench.journal(), [one, one].concat());
    assert!(claimable(&lock));
}

#[test]
fn card_flags_need_a_card_run() {
    let bench = Bench::new("usage");
    let (lock, probe, out) = (bench.lock(), bench.probe(), bench.out());
    let system = bench.system("ok");
    let lock_flag = ["--card-lock", text(&lock)];
    let probe_flag = ["--card-probe", probe.as_str()];
    for (name, more, part) in [
        (
            "lock",
            [&["--sut", &system][..], &lock_flag].concat(),
            "--card-lock",
        ),
        (
            "probe",
            [&["--sut", &system][..], &probe_flag].concat(),
            "--card-probe",
        ),
        (
            "builtin",
            [&["--builtin", "nearest"][..], &lock_flag].concat(),
            "--card-lock",
        ),
        ("gpu", vec!["--builtin", "nearest", "--gpu"], "--gpu"),
    ] {
        for command in ["run", "suite"] {
            let mut args = vec![
                command,
                "--dataset",
                text(&bench.dataset),
                "--out",
                text(&out),
            ];
            if command == "run" {
                args.extend(["--sequence", "disk"]);
            }
            args.extend(&more);
            let (code, message) = gtbench(&args);
            assert_one_line(code, 2, &message, &[part]);
            assert!(!out.exists() && !lock.exists(), "{name}: nothing was made");
        }
    }
}

#[test]
fn a_claimed_card_run_needs_no_pilot() {
    let bench = Bench::new("no-pilot-needed");
    let (lock, probe, out) = (bench.lock(), bench.probe(), bench.out());
    let system = bench.system("ok");
    let output = tool(&[
        "run",
        "--dataset",
        text(&bench.dataset),
        "--sequence",
        "disk",
    ])
    .args(["--out", text(&out), "--sut", &system, "--gpu"])
    .args(["--card-lock", text(&lock), "--card-probe", &probe])
    .env("PATH", "")
    .output()
    .unwrap();
    assert_eq!(outcome(output), (0, String::new()));
}

// The arguments only: a made-up pilot would have to be a program that takes pilot's flags.
#[test]
fn pilot_is_handed_the_limit() {
    let argv = ["up".to_string()];
    let limit = "30".parse::<TimeLimit>().unwrap();
    let pilot = Path::new("/p/pilot");
    let full = command_line(&argv, Some(pilot), Some(limit), Path::new("/r/job.json"));
    assert_eq!(
        full.join(" "),
        "/p/pilot run --gpu --name gtbench.sut --time-limit 30 -- up --job /r/job.json"
    );
    let plain = command_line(&argv, None, Some(limit), Path::new("/r/job.json"));
    assert_eq!(plain, ["up", "--job", "/r/job.json"]);
}

/// A made-up Linux file tree; `files` are paths below the root with their content.
fn tree(name: &str, files: &[(&str, &str)]) -> PathBuf {
    let root = folder(name);
    for (path, content) in files {
        let path = root.join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, content).unwrap();
    }
    root
}

const SYSTEM_FILES: [(&str, &str); 3] = [
    ("proc/sys/kernel/osrelease", "7.3.8\n"),
    (
        "etc/os-release",
        "NAME=Made\nPRETTY_NAME=\"Made-up Linux 26\"\n",
    ),
    ("sys/firmware/acpi/platform_profile", "balanced\n"),
];

#[test]
fn the_linux_reader_reads_every_file() {
    let files = [
        ("sys/class/drm/card1/device/vendor", "0x1002\n"),
        ("sys/class/drm/card1/device/device", "0x7550\n"),
        ("sys/class/drm/card1/device/gpu_busy_percent", "4\n"),
        (
            "sys/class/drm/card1/device/hwmon/hwmon3/freq1_input",
            "500000000\n",
        ),
        (
            "sys/class/drm/card1/device/hwmon/hwmon3/freq2_input",
            "1249000000\n",
        ),
        (
            "sys/class/drm/card1/device/hwmon/hwmon3/temp1_input",
            "41500\n",
        ),
        (
            "sys/class/drm/card1/device/hwmon/hwmon3/power1_average",
            "33000000\n",
        ),
        (
            "sys/class/drm/card1/device/hwmon/hwmon3/power1_input",
            "99000000\n",
        ),
        (
            "sys/class/drm/card1/device/hwmon/hwmon3/power1_cap",
            "304000000\n",
        ),
        (
            "sys/class/drm/card1/device/power_dpm_force_performance_level",
            "auto\n",
        ),
        (
            "sys/class/drm/card1/device/pp_power_profile_mode",
            "PROFILE_INDEX(NAME) CLOCK_TYPE(NAME) FPS\n 0 BOOTUP_DEFAULT :\n    0( GFXCLK) 0 1\n 5   COMPUTE*:\n    0( GFXCLK) 0 4\n",
        ),
        // A connector, not a card.
        ("sys/class/drm/card1-DP-1/status", "connected\n"),
    ];
    let root = tree("linux-full", &[&files[..], &SYSTEM_FILES].concat());
    let driver: Maybe<String> = if cfg!(unix) {
        #[cfg(unix)]
        std::os::unix::fs::symlink(
            "../../bus/pci/drivers/amdgpu",
            root.join("sys/class/drm/card1/device/driver"),
        )
        .unwrap();
        Some("amdgpu 7.3.8".to_string()).into()
    } else {
        None.into()
    };
    let found = card::linux_reading(&root, Duration::ZERO);
    assert_eq!(found.schema, "gtbench.card/1");
    assert_eq!(found.load_percent, Maybe::Known(4.0));
    assert_eq!(
        found.system,
        Maybe::Known("Made-up Linux 26, kernel 7.3.8".into())
    );
    assert_eq!(found.power_plan, Maybe::Known("balanced".into()));
    let [one] = found.cards.as_slice() else {
        panic!("{:?}", found.cards);
    };
    assert_eq!(one.name, Maybe::Known("0x1002:0x7550".into()));
    assert_eq!(one.driver, driver);
    assert_eq!(one.clock_mhz, Maybe::Known(500.0));
    assert_eq!(one.memory_clock_mhz, Maybe::Known(1249.0));
    assert_eq!(one.temperature_c, Maybe::Known(41.5));
    assert_eq!(one.power_w, Maybe::Known(33.0));
    assert_eq!(one.power_limit_w, Maybe::Known(304.0));
    assert_eq!(one.power_profile, Maybe::Known("auto, COMPUTE".into()));
}

#[test]
fn a_file_the_linux_reader_misses_is_not_available() {
    let root = tree(
        "linux-bare",
        &[("sys/class/drm/card0/device/vendor", "0x8086\n")],
    );
    let found = serde_json::to_value(card::linux_reading(&root, Duration::ZERO).cards).unwrap();
    let unknown = "not available";
    assert_eq!(
        found,
        json!([{
            "name": unknown, "driver": unknown, "clock_mhz": unknown,
            "memory_clock_mhz": unknown, "temperature_c": unknown, "power_w": unknown,
            "power_limit_w": unknown, "power_profile": unknown
        }])
    );
    let found = card::linux_reading(&root, Duration::ZERO);
    assert_eq!(found.load_percent, None.into());
    assert_eq!((found.system, found.power_plan), (None.into(), None.into()));
    let empty = card::linux_reading(&folder("linux-empty"), Duration::ZERO);
    assert_eq!((empty.load_percent, empty.cards.len()), (None.into(), 0));
}

#[test]
fn the_busiest_card_gives_the_load() {
    let files = [
        ("sys/class/drm/card0/device/vendor", "0x0001\n"),
        ("sys/class/drm/card0/device/gpu_busy_percent", "2\n"),
        ("sys/class/drm/card1/device/vendor", "0x0002\n"),
        ("sys/class/drm/card1/device/gpu_busy_percent", "55\n"),
        (
            "sys/class/drm/card1/device/hwmon/hwmon0/power1_input",
            "7000000\n",
        ),
    ];
    let root = tree("linux-two", &files);
    let found = card::linux_reading(&root, Duration::ZERO);
    assert_eq!(
        (found.load_percent, found.cards.len()),
        (Maybe::Known(55.0), 2)
    );
    assert_eq!(found.cards[1].power_w, Maybe::Known(7.0));
    // Which card is the busiest is unknown when one does not say.
    std::fs::remove_file(root.join("sys/class/drm/card0/device/gpu_busy_percent")).unwrap();
    assert_eq!(
        card::linux_reading(&root, Duration::ZERO).load_percent,
        None.into()
    );
}

#[test]
fn the_load_is_a_mean_over_the_time() {
    // Eleven looks: ten at an idle moment and one at a burst give 99 / 11.
    let mut looks = 0;
    let burst = card::mean_load(
        || {
            looks += 1;
            Some(if looks == 6 { 99.0 } else { 0.0 })
        },
        Duration::ZERO,
    );
    assert_eq!((burst, looks), (Some(9.0), 11));
    let mut looks = 0;
    let lost = card::mean_load(
        || {
            looks += 1;
            (looks < 11).then_some(5.0)
        },
        Duration::ZERO,
    );
    assert_eq!(lost, None);
}

#[test]
fn the_windows_line_is_read_with_nulls_as_not_available() {
    let line = r#"{"system":"Made-up Windows 10.0.1","load_percent":12.5,"power_plan":null,
        "cards":[{"driver":"1.2.3","name":"made-up card"},{"driver":null,"name":"second"}]}"#
        .replace('\n', " ");
    let found = card::windows_reading(&line).unwrap();
    assert_eq!(found.load_percent, Maybe::Known(12.5));
    assert_eq!(found.power_plan, None.into());
    assert_eq!(found.cards[0].driver, Maybe::Known("1.2.3".into()));
    assert_eq!(found.cards[1].driver, None.into());
    assert_eq!(found.cards[0].temperature_c, None.into());
    let empty =
        r#"{"system":"","load_percent":null,"power_plan":" ","cards":[{"driver":"","name":""}]}"#;
    let found = card::windows_reading(empty).unwrap();
    assert_eq!((found.system, found.power_plan), (None.into(), None.into()));
    assert_eq!(found.cards[0].name, None.into());
    assert_eq!(found.cards[0].driver, None.into());
    assert!(card::windows_reading("Get-CimInstance : failed").is_err());
}

#[test]
fn the_built_in_reading_of_this_machine_is_one_reading_or_an_error() {
    let start = Instant::now();
    match card::read(None) {
        Ok(found) => {
            // The load is a mean over a second.
            assert!(start.elapsed() >= Duration::from_secs(1));
            assert_eq!(found.source, ReadingSource::BuiltIn);
            assert!(matches!(&found.system, Maybe::Known(s) if !s.is_empty()));
            let written = serde_json::to_value(&found).unwrap();
            assert_eq!(written["source"], "built-in");
        }
        Err(e) => assert!(e.0.starts_with("the built-in card reading: "), "{e}"),
    }
}

#[test]
fn a_run_without_the_new_flags_is_written_as_before() {
    let bench = Bench::two_clips("unchanged");
    let (out, run_out) = (bench.out(), bench.dir.join("one"));
    let mut args = vec![
        "suite",
        "--dataset",
        text(&bench.dataset),
        "--out",
        text(&out),
    ];
    args.extend(CHECKER);
    args.extend(["--builtin", "bilinear"]);
    assert_eq!(gtbench(&args), (0, String::new()));
    let scores = std::fs::read(out.join("scores.json")).unwrap();
    // Of the file that the code before this piece wrote for the same clips.
    assert_eq!(
        sha256::hex(&scores),
        "308dd9a7fc5bb189e287734f02a3046d4a7d0e4d6a731232ca3ff00eaf503574"
    );
    let file = std::fs::read_to_string(out.join("first/run.json")).unwrap();
    assert!(!file.contains("same_frames") && !file.contains(text(&run_out)));
    let record: Value = serde_json::from_str(&file).unwrap();
    let not = "not recorded";
    assert_eq!(record["card_state"], json!({ "before": not, "after": not }));
    // In the order they are written.
    let keys = [
        "schema",
        "job",
        "command",
        "wall_time",
        "card_state",
        "result",
        "checker",
        "report",
    ];
    let places: Vec<usize> = keys
        .iter()
        .map(|k| file.find(&format!("\n  \"{k}\":")).unwrap())
        .collect();
    assert!(places.is_sorted(), "{places:?}");
    assert_eq!(record.as_object().unwrap().len(), keys.len());
    let parsed: gtbench::harness::RunRecord = serde_json::from_str(&file).unwrap();
    assert_eq!(parsed.card_state.before, Recorded::from(None));
}
