//! The comparison of two systems' speed (SPEC.md section 9.5). The arithmetic is tried with made-up
//! times; for the rest this test program starts itself as the systems and the probe.

mod dataset_fixture;

use dataset_fixture::fakes::{
    claimable, fake, hang, journal, kill_while_running, leave_behind, note, reading, wait_for_go,
};
use dataset_fixture::{gtbench, outcome, picture, text, tiny, tool, written};
use gtbench::card::Reading;
use gtbench::harness::{frame_file, Job, Label, RESULT_FILE};
use gtbench::npy::{Npy, NpyData};
use gtbench::sut::run_builtin;
use gtbench::timing::{disturbed, median_after, results, Comparison, Repeats, Side, TimedRun};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

const GOOD: Repeats = Repeats {
    a_repeatable: true,
    b_repeatable: true,
    a_equals_b: true,
};

/// The runs of `rounds` rounds; `time` gives the time from the round, the system and the place,
/// counted from 1 over all runs. It stands for the reported time as well.
fn made(rounds: u32, time: impl Fn(u32, Side, u32) -> f64) -> Vec<TimedRun> {
    let mut runs = Vec::new();
    for round in 1..=rounds {
        let order = if round % 2 == 1 {
            [Side::A, Side::B, Side::B, Side::A]
        } else {
            [Side::B, Side::A, Side::A, Side::B]
        };
        for system in order {
            let ms = time(round, system, runs.len() as u32 + 1);
            runs.push(TimedRun {
                round,
                system,
                wall_ms: ms,
                frame_ms: Some(ms),
            });
        }
    }
    runs
}

/// Both systems take `100 + place`, and b `more` above that.
fn drifting(rounds: u32, more: impl Fn(u32) -> f64) -> Vec<TimedRun> {
    made(rounds, |round, side, p| {
        let extra = if side == Side::B { more(round) } else { 0.0 };
        100.0 + f64::from(p) + extra
    })
}

fn wall(runs: &[TimedRun]) -> Comparison {
    results(runs, &GOOD, &[]).0
}

#[test]
fn an_even_drift_is_no_difference() {
    // Round 1: a (101 + 104) / 2 = 102.5 = b (102 + 103) / 2. Round 2: b (105 + 108) / 2 = a (106 + 107) / 2.
    let found = wall(&drifting(6, |_| 0.0));
    assert_eq!(found.difference_ms.per_round, [0.0; 6]);
    assert_eq!(found.faster, None);
}

#[test]
fn a_slow_first_run_after_the_rest_names_nobody() {
    // The first counted run of every round takes 10 more: 5 in the mean, once for a, once for b.
    let runs = made(6, |_, _, p| if p % 4 == 1 { 110.0 } else { 100.0 });
    let found = wall(&runs);
    assert_eq!(
        found.difference_ms.per_round,
        [-5.0, 5.0, -5.0, 5.0, -5.0, 5.0]
    );
    assert_eq!(found.faster, None);
}

#[test]
fn a_difference_of_rounding_alone_is_none() {
    // The mean of 0.1 and 0.7 lies 5e-17 beside 0.4.
    let runs = made(6, |_, side, p| match side {
        Side::B => 0.4,
        Side::A => [0.1, 0.7][(p % 2) as usize],
    });
    assert_ne!((0.1 + 0.7) / 2.0, 0.4);
    let found = wall(&runs);
    assert_eq!(found.difference_ms.per_round, [0.0; 6]);
    assert_eq!(found.faster, None);
}

#[test]
fn six_rounds_one_way_name_the_faster() {
    let found = wall(&drifting(6, |_| 10.0));
    assert_eq!(found.difference_ms.per_round, [10.0; 6]);
    assert_eq!(found.faster, Some(Side::A));
    // a has the places 1, 4, 6, 7, 9, 12, 14, 15, 17, 20, 22, 23: the middle two are 112 and 114.
    let a = found.a;
    assert_eq!(
        (a.count, a.min_ms, a.median_ms, a.max_ms),
        (12, 101.0, 113.0, 123.0)
    );
    // b has 10 above the places 2, 3, 5, 8, 10, 11, 13, 16, 18, 19, 21, 24: the middle two are 121 and 123.
    let b = found.b;
    assert_eq!(
        (b.count, b.min_ms, b.median_ms, b.max_ms),
        (12, 112.0, 122.0, 134.0)
    );
    let swapped = wall(&drifting(6, |_| -10.0));
    assert_eq!(swapped.difference_ms.per_round, [-10.0; 6]);
    assert_eq!(swapped.faster, Some(Side::B));
}

#[test]
fn few_rounds_do_not_decide() {
    for (rounds, label) in [
        (5, Label::Measured),
        (3, Label::Measured),
        (2, Label::SingleRun),
        (1, Label::SingleRun),
    ] {
        let (wall, frame) = results(&drifting(rounds, |_| 10.0), &GOOD, &[]);
        assert_eq!((wall.label, wall.faster), (label, None), "{rounds}");
        let frame = frame.unwrap();
        assert_eq!(
            (frame.label, frame.faster),
            (Label::Reported, None),
            "{rounds}"
        );
    }
}

#[test]
fn one_round_the_other_way_leaves_it_open() {
    for odd in [-10.0, 0.0] {
        let found = wall(&drifting(6, |round| if round == 3 { odd } else { 10.0 }));
        let d = found.difference_ms;
        assert_eq!((d.min, d.median, d.max), (odd, 10.0, 10.0));
        assert_eq!(found.faster, None, "{odd}");
    }
}

#[test]
fn a_system_that_varies_or_a_disturbed_round_leaves_it_open() {
    let runs = drifting(6, |_| 10.0);
    let mut open = results(&runs, &GOOD, &[]);
    open.0.faster = None;
    open.1.as_mut().unwrap().faster = None;
    let vary = |a_repeatable, b_repeatable| Repeats {
        a_repeatable,
        b_repeatable,
        ..GOOD
    };
    for (name, frames, spoiled) in [
        ("a", vary(false, true), vec![]),
        ("b", vary(true, false), vec![]),
        ("disturbed", GOOD, vec![3]),
    ] {
        assert_eq!(results(&runs, &frames, &spoiled), open, "{name}");
    }
}

#[test]
fn one_run_without_a_reported_time_drops_the_frame_result() {
    let mut runs = drifting(6, |_| 10.0);
    let full = results(&runs, &GOOD, &[]);
    assert!(full.1.is_some());
    runs[13].frame_ms = None;
    assert_eq!(results(&runs, &GOOD, &[]), (full.0, None));
}

#[test]
fn the_warm_up_frames_are_left_out() {
    let times = [1000.0, 10.0, 30.0, 20.0];
    // Of 10, 20, 30, 1000; of 10, 20, 30; of 20, 30; of 20.
    for (warm_up, median) in [(0, 25.0), (1, 20.0), (2, 25.0), (3, 20.0)] {
        assert_eq!(median_after(&times, warm_up), median, "{warm_up}");
    }
}

fn parsed(mut value: Value) -> Reading {
    value["source"] = json!("probe");
    serde_json::from_value(value).unwrap()
}

/// The disturbed rounds of four rounds whose reading number `at` is `changed`.
fn marked(at: usize, changed: &Value) -> Vec<u32> {
    let mut readings = vec![parsed(reading(json!(3))); 5];
    readings[at] = parsed(changed.clone());
    disturbed(&readings)
}

/// Reading 2, counted from 0, lies between the rounds 2 and 3.
fn marks_both_neighbours(change: impl Fn(&mut Value)) {
    let mut changed = reading(json!(3));
    change(&mut changed);
    assert_eq!(marked(2, &changed), [2, 3], "{changed}");
}

#[test]
fn a_busy_card_disturbs_the_rounds_beside_the_reading() {
    marks_both_neighbours(|r| r["load_percent"] = json!(10.5));
}

#[test]
fn an_unknown_load_disturbs() {
    marks_both_neighbours(|r| r["load_percent"] = json!("not available"));
}

#[test]
fn another_system_disturbs() {
    marks_both_neighbours(|r| r["system"] = json!("another"));
}

#[test]
fn another_power_plan_disturbs() {
    marks_both_neighbours(|r| r["power_plan"] = json!("performance"));
}

#[test]
fn another_card_name_disturbs() {
    marks_both_neighbours(|r| r["cards"][0]["name"] = json!("another"));
}

#[test]
fn another_driver_disturbs() {
    marks_both_neighbours(|r| r["cards"][0]["driver"] = json!("made-up 2"));
}

#[test]
fn another_power_profile_disturbs() {
    marks_both_neighbours(|r| r["cards"][0]["power_profile"] = json!("high"));
}

#[test]
fn another_power_limit_disturbs() {
    marks_both_neighbours(|r| r["cards"][0]["power_limit_w"] = json!(230));
}

#[test]
fn a_card_more_disturbs() {
    marks_both_neighbours(|r| {
        let card = r["cards"][0].clone();
        r["cards"].as_array_mut().unwrap().push(card);
    });
}

#[test]
fn a_load_at_the_limit_and_a_warmer_card_mark_nothing() {
    let mut changed = reading(json!(10));
    for field in ["temperature_c", "clock_mhz", "memory_clock_mhz", "power_w"] {
        changed["cards"][0][field] = json!(999);
    }
    assert_eq!(marked(2, &changed), [0u32; 0]);
}

#[test]
fn the_last_reading_marks_the_last_round_only() {
    let busy = reading(json!(90));
    assert_eq!(marked(1, &busy), [1, 2]);
    assert_eq!(marked(4, &busy), [4]);
}

/// A dataset, and beside it the folder where the fakes keep their notes.
struct Bench {
    dataset: PathBuf,
    dir: PathBuf,
}

impl Bench {
    fn new(name: &str) -> Bench {
        let dataset = written(name, &tiny());
        let dir = dataset.parent().unwrap().to_path_buf();
        Bench { dataset, dir }
    }

    fn lock(&self) -> PathBuf {
        self.dir.join("card.lock")
    }

    fn out(&self) -> PathBuf {
        self.dir.join("run")
    }

    /// The fake that notes itself as `side` and does what `mode` says.
    fn system(&self, side: &str, mode: &str) -> String {
        format!("{} {side} {mode} {}", fake("fake_timed"), text(&self.dir))
    }

    fn probe(&self) -> String {
        format!("{} {}", fake("fake_probe"), text(&self.dir))
    }

    /// What the probe prints at its `call`th call and after it.
    fn reply(&self, call: usize, what: impl ToString) {
        let path = self.dir.join(format!("reply-{call}"));
        std::fs::write(path, what.to_string()).unwrap();
    }

    fn args<'a>(&'a self, a: &'a str, b: &'a str, out: &'a Path) -> Vec<&'a str> {
        let mut args = vec![
            "time",
            "--dataset",
            text(&self.dataset),
            "--sequence",
            "disk",
        ];
        args.extend(["--a", a, "--b", b, "--out", text(out)]);
        args
    }

    fn time(&self, a: &str, b: &str, more: &[&str]) -> (i32, String) {
        let out = self.out();
        let mut args = self.args(a, b, &out);
        args.extend(more);
        gtbench(&args)
    }

    /// Both systems are the fake, a in mode `a` and b in mode `b`.
    fn fakes(&self, a: &str, b: &str, more: &[&str]) -> (i32, String) {
        self.time(&self.system("a", a), &self.system("b", b), more)
    }

    /// The same under the claim on `card.lock`, read by the fake probe.
    fn card(&self, b: &str, more: &[&str]) -> (i32, String) {
        let (lock, probe) = (self.lock(), self.probe());
        let mut args = vec!["--gpu", "--card-lock", text(&lock), "--card-probe", &probe];
        args.extend(more);
        self.fakes("ok", b, &args)
    }

    fn timing(&self) -> Value {
        let file = std::fs::read_to_string(self.out().join("timing.json")).unwrap();
        serde_json::from_str(&file).unwrap()
    }

    fn assert_no_timing(&self) {
        assert!(!self.out().join("timing.json").exists());
    }

    fn assert_nothing_started(&self) {
        assert!(journal(&self.dir).is_empty() && !self.out().exists());
    }
}

/// The system under test: `nearest`, reporting its place among all starts as every frame time,
/// but for what `mode` says at the start that its number names, as in `nan-4`.
#[test]
#[ignore = "started by the tests as a system under test, not a test of its own"]
fn fake_timed() {
    let args: Vec<String> = std::env::args().collect();
    // Without a job somebody ran the ignored tests by hand.
    let [.., side, mode, dir, flag, job] = args.as_slice() else {
        return;
    };
    if flag != "--job" {
        return;
    }
    let dir = Path::new(dir);
    let job = Job::read(Path::new(job)).unwrap();
    let start = note(dir, side);
    let place = journal(dir).len();
    if std::fs::read_dir(&job.out_dir).unwrap().next().is_some() {
        std::process::exit(9);
    }
    let mode = match mode.split_once('-') {
        Some((what, at)) if at == start.to_string() => what,
        Some(_) => "",
        None => mode.as_str(),
    };
    match mode {
        "hang" => hang(dir),
        "exit3" => std::process::exit(3),
        "wait" => wait_for_go(dir),
        "leave" => leave_behind(dir),
        "link" => replace_run_folder(&job.out_dir, dir),
        _ => {}
    }
    run_builtin("nearest", &job).unwrap();
    let frame = job.out_dir.join(frame_file(1));
    match mode {
        "missing" => std::fs::remove_file(&frame).unwrap(),
        "nan" | "differ" => {
            let mut image = picture(&frame);
            image.data[0] = if mode == "nan" {
                f32::NAN
            } else {
                image.data[0] + 0.5
            };
            Npy::from_image(&image).write(&frame).unwrap();
        }
        "shape" => {
            let data = NpyData::F32(vec![0.0; 12]);
            let shape = vec![2, 2, 3];
            Npy { shape, data }.write(&frame).unwrap();
        }
        _ => {}
    }
    let times = match mode {
        "silent" => None,
        "negative" => Some(vec![1.0, -1.0, 1.0, 1.0]),
        "huge" => Some(vec![1.0, 1e308, 1.0, 1.0]),
        "count" => Some(vec![1.0; 3]),
        "warm" => Some(vec![1000.0, 10.0, 30.0, 20.0]),
        _ => Some(vec![place as f64; job.frames.len()]),
    };
    let path = job.out_dir.join(RESULT_FILE);
    let mut result: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    result["frame_ms"] = json!(times);
    std::fs::write(path, result.to_string()).unwrap();
}

/// Moves the run folder away and puts a link to `elsewhere` in its place, which has an `out` too.
fn replace_run_folder(out_dir: &Path, dir: &Path) {
    let run = out_dir.parent().unwrap();
    std::fs::rename(run, dir.join("moved")).unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(dir.join("elsewhere"), run).unwrap();
}

/// What `leave_behind` starts; its last argument is the folder of the notes.
#[test]
#[ignore = "started by the tests as a program that a system leaves behind"]
fn fake_leftover() {
    dataset_fixture::fakes::leftover();
}

/// The card probe: prints the reply of this call, or of the last earlier one that has a reply.
#[test]
#[ignore = "started by the tests as a card probe, not a test of its own"]
fn fake_probe() {
    use std::io::Write;
    let args: Vec<String> = std::env::args().collect();
    let [.., mark, dir] = args.as_slice() else {
        return;
    };
    if mark != "--" {
        return;
    }
    let dir = Path::new(dir);
    let call = note(dir, "probe");
    let reply = (1..=call)
        .rev()
        .find_map(|n| std::fs::read_to_string(dir.join(format!("reply-{n}"))).ok())
        .unwrap_or_else(|| reading(json!(3)).to_string());
    // Not print!, which the test runner would keep to itself.
    let mut out = std::io::stdout();
    write!(out, "\n{reply}").unwrap();
    out.flush().unwrap();
    std::process::exit(0);
}

/// Who starts in the first three rounds: two uncounted runs, then the four that count.
const ROUNDS: [[&str; 6]; 3] = [
    ["a", "b", "a", "b", "b", "a"],
    ["b", "a", "b", "a", "a", "b"],
    ["a", "b", "a", "b", "b", "a"],
];

#[test]
fn rounds_turn_round_and_start_with_an_uncounted_run_of_each() {
    let bench = Bench::new("time-order");
    assert_eq!(
        bench.fakes("ok", "ok", &["--rounds", "3"]),
        (0, String::new())
    );
    let free: Vec<String> = ROUNDS
        .concat()
        .iter()
        .map(|who| format!("{who} free"))
        .collect();
    assert_eq!(journal(&bench.dir), free);
    let found = bench.timing();
    assert_eq!(found["schema"], "gtbench.timing/1");
    let uncounted = found["uncounted"].as_array().unwrap();
    let runs = found["runs"].as_array().unwrap();
    assert_eq!((uncounted.len(), runs.len()), (6, 12));
    for (list, first, count) in [(uncounted, 0, 2), (runs, 2, 4)] {
        for (i, run) in list.iter().enumerate() {
            let (round, place) = (i / count, first + i % count);
            assert_eq!(run["round"], round + 1);
            assert_eq!(run["system"], ROUNDS[round][place]);
            // The fake reports its place among all starts, from 1.
            assert_eq!(run["frame_ms"], (round * 6 + place + 1) as f64);
            assert!(run["wall_ms"].as_f64().unwrap() > 0.0);
        }
    }
}

#[test]
fn six_rounds_are_the_default() {
    let bench = Bench::new("time-default");
    assert_eq!(bench.fakes("ok", "ok", &[]), (0, String::new()));
    assert_eq!(bench.timing()["runs"].as_array().unwrap().len(), 24);
}

#[test]
fn bad_numbers_start_nothing() {
    let bench = Bench::new("time-numbers");
    for (flag, value) in [
        ("--rounds", "0"),
        ("--rounds", "1001"),
        ("--rounds", "1.5"),
        // The sequence has 4 frames.
        ("--warm-up", "4"),
        ("--warm-up", "-1"),
    ] {
        let (code, message) = bench.fakes("ok", "ok", &[flag, value]);
        assert_eq!(code, 2, "{flag} {value}: {message}");
        assert!(message.contains(flag), "{message}");
        bench.assert_nothing_started();
    }
}

#[test]
fn every_start_finds_its_folder_empty() {
    let bench = Bench::new("time-empty");
    assert_eq!(
        bench.fakes("ok", "ok", &["--rounds", "2"]),
        (0, String::new())
    );
}

#[test]
fn the_warm_up_reaches_the_reported_times() {
    let bench = Bench::new("time-warm");
    let more = ["--rounds", "1", "--warm-up", "1"];
    assert_eq!(bench.fakes("warm", "warm", &more), (0, String::new()));
    for run in bench.timing()["runs"].as_array().unwrap() {
        assert_eq!(run["frame_ms"], 20.0);
    }
}

#[test]
fn only_a_counted_run_without_a_reported_time_drops_the_frame_result() {
    for (name, mode, dropped) in [
        ("uncounted", "silent-1", false),
        ("counted", "silent-2", true),
    ] {
        let bench = Bench::new(&format!("time-silent-{name}"));
        let done = bench.fakes(mode, "ok", &["--rounds", "1"]);
        assert_eq!(done, (0, String::new()), "{name}");
        assert_eq!(bench.timing()["frame"].is_null(), dropped, "{name}");
        assert!(!bench.timing()["wall"].is_null());
    }
}

#[test]
fn a_system_that_changes_a_sample_is_not_named() {
    for mode in ["differ-3", "differ-1"] {
        let bench = Bench::new(&format!("time-{mode}"));
        assert_eq!(bench.fakes("ok", mode, &[]), (0, String::new()), "{mode}");
        let found = bench.timing();
        assert_eq!(found["frames"]["a_repeatable"], true, "{mode}");
        assert_eq!(found["frames"]["b_repeatable"], false, "{mode}");
        assert_eq!(found["runs"].as_array().unwrap().len(), 24, "{mode}");
        assert!(found["wall"]["faster"].is_null() && found["frame"]["faster"].is_null());
    }
}

#[test]
fn equal_systems_write_equal_frames() {
    let bench = Bench::new("time-equal");
    assert_eq!(
        bench.fakes("ok", "ok", &["--rounds", "1"]),
        (0, String::new())
    );
    assert_eq!(bench.timing()["frames"]["a_equals_b"], true);
    let other = Bench::new("time-unequal");
    let done = other.time("builtin:nearest", "builtin:bilinear", &["--rounds", "1"]);
    assert_eq!(done, (0, String::new()));
    assert_eq!(other.timing()["frames"]["a_equals_b"], false);
}

#[test]
fn a_bad_run_of_one_system_ends_the_comparison() {
    for (mode, more, part) in [
        ("missing-4", vec![], "is missing"),
        ("nan-4", vec![], "NaN"),
        ("shape-4", vec![], "shape"),
        ("exit3-4", vec![], "failed"),
        // Ten seconds, so that a busy machine does not stop the runs before the hang.
        ("hang-4", vec!["--time-limit", "10"], "--time-limit"),
        ("negative-4", vec![], "frame_ms[1]"),
        ("huge-4", vec![], "frame_ms[1]"),
        ("leave-4", vec![], "left a program running"),
        ("count-4", vec![], "frame_ms has 3 entries"),
    ] {
        let bench = Bench::new(&format!("time-bad-{mode}"));
        let (code, message) = bench.fakes("ok", mode, &more);
        assert_eq!(code, 1, "{mode}: {message}");
        assert_eq!(message.lines().count(), 1, "{message}");
        // The fourth start of b is its uncounted run of round 2.
        for part in ["system b, round 2", part] {
            assert!(message.contains(part), "{part} is not in: {message}");
        }
        bench.assert_no_timing();
    }
}

#[test]
fn built_in_systems_are_compared_without_a_card() {
    let bench = Bench::new("time-builtin");
    let done = bench.time("builtin:nearest", "builtin:bilinear", &["--rounds", "2"]);
    assert_eq!(done, (0, String::new()));
    let found = bench.timing();
    assert_eq!(found["claim"], "none");
    assert_eq!(found["readings"], json!([]));
    assert_eq!(found["disturbed"], json!([]));
    assert!(found["frame"].is_null());
    assert_eq!(found["wall"]["label"], "SINGLE RUN");
    for side in ["a", "b"] {
        let dir = bench.out().join(side);
        assert!(dir.join("job.json").exists() && dir.join("out/0003.npy").exists());
    }
}

#[test]
fn the_last_line_says_why_it_is_not_decided() {
    let bench = Bench::new("time-line");
    let out = bench.out();
    let mut args = bench.args("builtin:nearest", "builtin:nearest", &out);
    args.extend(["--rounds", "2"]);
    let output = tool(&args).output().unwrap();
    let printed = String::from_utf8(output.stdout.clone()).unwrap();
    assert_eq!(outcome(output), (0, String::new()));
    assert_eq!(printed.lines().count(), 1, "{printed}");
    for part in ["median", "not decided", "too few rounds", "(SINGLE RUN)"] {
        assert!(printed.contains(part), "{part} is not in: {printed}");
    }
}

#[test]
fn a_system_that_is_not_one_starts_nothing() {
    let bench = Bench::new("time-usage");
    let ok = bench.system("a", "ok");
    for (a, b, part) in [
        ("builtin:nope", ok.as_str(), "nope"),
        (ok.as_str(), "builtin:nope", "nope"),
        ("", ok.as_str(), "--a"),
        (ok.as_str(), "", "--b"),
    ] {
        let (code, message) = bench.time(a, b, &[]);
        assert_eq!(code, 2, "{a} / {b}: {message}");
        assert!(message.contains(part), "{message}");
        bench.assert_nothing_started();
    }
    let out = bench.out();
    for missing in ["--a", "--b"] {
        let mut args = bench.args("builtin:nearest", "builtin:nearest", &out);
        let at = args.iter().position(|a| *a == missing).unwrap();
        args.drain(at..at + 2);
        let (code, message) = gtbench(&args);
        assert_eq!(code, 2, "{message}");
        assert!(message.contains(missing), "{message}");
        bench.assert_nothing_started();
    }
}

#[test]
fn card_flags_and_a_card_run_go_together() {
    let bench = Bench::new("time-card-usage");
    let (lock, probe) = (bench.lock(), bench.probe());
    let (ok, builtin) = (bench.system("a", "ok"), "builtin:nearest");
    for (a, b, more, part) in [
        (ok.as_str(), builtin, vec!["--gpu"], "--card-lock"),
        (
            builtin,
            builtin,
            vec!["--gpu", "--card-lock", text(&lock)],
            "--gpu",
        ),
        (
            ok.as_str(),
            builtin,
            vec!["--card-lock", text(&lock)],
            "--card-lock",
        ),
        (
            ok.as_str(),
            builtin,
            vec!["--card-probe", probe.as_str()],
            "--card-probe",
        ),
        (builtin, builtin, vec!["--time-limit", "5"], "--time-limit"),
    ] {
        let (code, message) = bench.time(a, b, &more);
        assert_eq!(code, 2, "{more:?}: {message}");
        assert!(message.contains(part), "{message}");
        bench.assert_nothing_started();
        assert!(!lock.exists());
    }
}

#[test]
fn the_card_is_claimed_and_read_around_every_round() {
    let bench = Bench::new("time-card");
    assert_eq!(bench.card("ok", &["--rounds", "2"]), (0, String::new()));
    let held: Vec<String> = [
        &["probe"],
        &ROUNDS[0][..],
        &["probe"],
        &ROUNDS[1],
        &["probe"],
    ]
    .concat()
    .iter()
    .map(|who| format!("{who} held"))
    .collect();
    assert_eq!(journal(&bench.dir), held);
    assert!(claimable(&bench.lock()));
    let found = bench.timing();
    assert_eq!(found["claim"], "card-lock");
    assert_eq!(found["readings"].as_array().unwrap().len(), 3);
    assert_eq!(found["disturbed"], json!([]));
}

#[test]
fn the_claim_ends_after_a_failure_and_a_refusal() {
    for (name, mode, load, code) in [("failed", "exit3-4", 3, 1), ("refused", "ok", 11, 2)] {
        let bench = Bench::new(&format!("time-claim-{name}"));
        bench.reply(1, reading(json!(load)));
        let (found, message) = bench.card(mode, &[]);
        assert_eq!(found, code, "{name}: {message}");
        assert!(claimable(&bench.lock()), "{name}");
    }
}

#[test]
fn a_busy_card_between_rounds_is_recorded_and_decides_nothing() {
    let bench = Bench::new("time-disturbed");
    // The second reading lies between the rounds 1 and 2.
    bench.reply(2, reading(json!(50)));
    bench.reply(3, reading(json!(3)));
    assert_eq!(bench.card("ok", &[]), (0, String::new()));
    let found = bench.timing();
    assert_eq!(found["disturbed"], json!([1, 2]));
    assert!(found["wall"]["faster"].is_null());
}

#[test]
fn a_first_reading_that_says_too_little_is_refused() {
    let unknown = json!("not available");
    let changed = |change: &dyn Fn(&mut Value)| {
        let mut r = reading(json!(3));
        change(&mut r);
        r
    };
    for (name, first, part) in [
        ("load", reading(json!(11)), "load_percent"),
        ("none", changed(&|r| r["cards"] = json!([])), "cards"),
        (
            "names",
            changed(&|r| r["cards"][0]["name"] = unknown.clone()),
            "cards",
        ),
        (
            "drivers",
            changed(&|r| r["cards"][0]["driver"] = unknown.clone()),
            "cards",
        ),
        (
            "empty",
            changed(&|r| r["cards"][0]["name"] = json!("")),
            "cards",
        ),
        (
            "no-system",
            changed(&|r| r["system"] = json!(" ")),
            "system",
        ),
        (
            "split",
            changed(&|r| {
                let mut other = r["cards"][0].clone();
                r["cards"][0]["driver"] = unknown.clone();
                other["name"] = unknown.clone();
                r["cards"].as_array_mut().unwrap().push(other);
            }),
            "cards",
        ),
        (
            "system",
            changed(&|r| r["system"] = unknown.clone()),
            "system",
        ),
    ] {
        let bench = Bench::new(&format!("time-first-{name}"));
        bench.reply(1, first);
        let (code, message) = bench.card("ok", &[]);
        assert_eq!(code, 2, "{name}: {message}");
        assert!(message.contains(part), "{name}: {message}");
        assert_eq!(journal(&bench.dir), ["probe held"], "{name}");
        assert!(!bench.out().exists(), "{name}");
        assert!(claimable(&bench.lock()), "{name}");
    }
    let bench = Bench::new("time-first-one-of-two");
    bench.reply(
        1,
        changed(&|r| {
            let mut bare = r["cards"][0].clone();
            bare["name"] = unknown.clone();
            bare["driver"] = unknown.clone();
            r["cards"].as_array_mut().unwrap().insert(0, bare);
        }),
    );
    assert_eq!(bench.card("ok", &["--rounds", "1"]), (0, String::new()));
}

#[test]
fn a_probe_that_fails_later_ends_the_comparison() {
    let bench = Bench::new("time-probe-later");
    bench.reply(3, "not a reading");
    let (code, message) = bench.card("ok", &[]);
    assert_eq!(code, 2, "{message}");
    assert!(message.contains("--card-probe"), "{message}");
    bench.assert_no_timing();
    assert!(claimable(&bench.lock()));
}

#[test]
fn a_killed_comparison_leaves_the_claim_to_the_system() {
    let bench = Bench::new("time-killed");
    let (lock, probe, out) = (bench.lock(), bench.probe(), bench.out());
    let (a, b) = (bench.system("a", "wait"), bench.system("b", "ok"));
    let mut args = bench.args(&a, &b, &out);
    args.extend(["--gpu", "--card-lock", text(&lock), "--card-probe", &probe]);
    kill_while_running(&args, &bench.dir, &lock);
}

// The next start would empty the folder `out` beside whatever the link points at.
#[cfg(unix)]
#[test]
fn a_folder_put_in_place_of_the_run_folder_is_not_emptied() {
    let bench = Bench::new("time-link");
    let precious = bench.dir.join("elsewhere/out/precious");
    std::fs::create_dir_all(precious.parent().unwrap()).unwrap();
    std::fs::write(&precious, "not of this run").unwrap();
    let (code, message) = bench.fakes("link-1", "ok", &["--rounds", "1"]);
    assert_eq!(code, 1, "{message}");
    assert!(message.contains("was replaced"), "{message}");
    assert!(precious.exists());
}

#[test]
fn a_command_that_cannot_start_is_an_input_error() {
    let bench = Bench::new("time-missing");
    let missing = bench.dir.join("no-such-system");
    let (code, message) = bench.time("builtin:nearest", text(&missing), &[]);
    assert_eq!(code, 2, "{message}");
    assert!(message.contains("system b") && message.contains("did not start"));
    bench.assert_no_timing();
}
