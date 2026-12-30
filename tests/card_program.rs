//! The example program of `examples/card/` as a system under test (SPEC.md sections 9, 9.4 and 9.5).
//! It has to be built first, which needs Windows and its SDK, so these tests run only when
//! `GTBENCH_CARD_PROGRAM` names it. Every start uses `--warp`, the renderer that runs on the processor.

mod dataset_fixture;

use dataset_fixture::{disk_layers, gtbench, outcome, picture, text, upscaled, written};
use gtbench::harness::{frame_file, make_job, Job};
use gtbench::image::Image;
use gtbench::manifest::Manifest;
use gtbench::npy::Npy;
use gtbench::sut::run_builtin;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::Command;

const FRAMES: u32 = 6;

/// The program under test, or `None` with a line that says why the test does nothing.
fn program() -> Option<String> {
    let Ok(path) = std::env::var("GTBENCH_CARD_PROGRAM") else {
        println!("GTBENCH_CARD_PROGRAM is not set: the card program is not tested");
        return None;
    };
    Some(path)
}

/// `path` as one word of a command (SPEC section 10).
fn quoted(path: &str) -> String {
    format!("'{}'", path.replace('\'', "''"))
}

/// A dataset with the one jittered sequence `s`, `size` the reference and `from` the input.
fn clips(name: &str, size: [usize; 2], from: [usize; 2]) -> PathBuf {
    let layers = disk_layers([size[0] as i32 / 3, size[1] as i32 / 2], size[1] as i32 / 4);
    let recipe = json!({
        "schema": "gtbench.recipe/1",
        "seed": "0x7",
        "sequences": [{
            "id": "s",
            "scene": { "width": size[0], "height": size[1], "layers": layers },
            "frames": FRAMES,
            "ref_samples": 4,
            "in_width": from[0],
            "in_height": from[1],
            "jitter_period": 8,
            "input_ops": []
        }]
    });
    written(name, &recipe)
}

/// `gtbench run` of `system` on the clips; returns the run folder.
fn run(dataset: &Path, name: &str, system: &str) -> PathBuf {
    let out = dataset.with_file_name(name);
    let done = gtbench(&[
        "run",
        "--dataset",
        text(dataset),
        "--sequence",
        "s",
        "--out",
        text(&out),
        "--sut",
        system,
    ]);
    let log = std::fs::read_to_string(out.join("system.log")).unwrap_or_default();
    assert_eq!(done, (0, String::new()), "{log}");
    out
}

fn bytes(run: &Path) -> Vec<Vec<u8>> {
    (0..FRAMES)
        .map(|t| std::fs::read(run.join("out").join(frame_file(t))).unwrap())
        .collect()
}

/// The largest difference of any sample, after a look that the shapes are equal.
fn largest(found: &Image, wanted: &Image) -> f32 {
    let shape = |i: &Image| (i.height, i.width, i.channels);
    assert_eq!(shape(found), shape(wanted));
    let pairs = found.data.iter().zip(&wanted.data);
    pairs.fold(0.0, |max, (a, b)| {
        let d = (a - b).abs();
        assert!(d.is_finite(), "a sample is {a}");
        max.max(d)
    })
}

/// The job of the clips, with its frames to be written to `out`.
fn job(dataset: &Path, out: &str) -> Job {
    let entry = &Manifest::read(dataset).unwrap().sequences[0];
    make_job(dataset, entry, &dataset.with_file_name(out)).unwrap()
}

/// Writes `content` beside the clips and starts the program on it, without the harness.
fn direct(
    program: &str,
    dataset: &Path,
    content: impl AsRef<[u8]>,
    flags: &[&str],
) -> (i32, String) {
    let file = dataset.with_file_name("job.json");
    std::fs::write(&file, content).unwrap();
    let output = Command::new(program)
        .args(flags)
        .arg("--job")
        .arg(&file)
        .output()
        .unwrap();
    outcome(output)
}

fn encoded(job: &Job) -> String {
    serde_json::to_string_pretty(job).unwrap()
}

#[test]
fn the_picture_is_that_of_the_builtin_bilinear() {
    let Some(program) = program() else { return };
    let mut worst = 0.0f32;
    for (name, from) in [("1.5", [32, 24]), ("2", [24, 18]), ("3", [16, 12])] {
        let dataset = clips(&format!("card-program-factor-{name}"), [48, 36], from);
        let out = run(&dataset, "run", &format!("{} --warp", quoted(&program)));
        for (t, wanted) in (0..).zip(upscaled(&dataset, "bilinear")) {
            let found = picture(&out.join("out").join(frame_file(t)));
            let d = largest(&found, &wanted);
            assert!(d <= 1e-4, "factor {name}, frame {t}: {d}");
            worst = worst.max(d);
        }
    }

    // One channel, which the harness's clips do not have: the first channel of each input.
    let dataset = clips("card-program-grey", [48, 36], [24, 18]);
    let mut grey = job(&dataset, "grey-out");
    for frame in &mut grey.frames {
        let colour = picture(&frame.input);
        let data = colour.data.iter().step_by(colour.channels).copied();
        let shape = vec![colour.height, colour.width, 1];
        frame.input = dataset.with_file_name(frame_file(frame.index));
        Npy::f32(shape, data.collect()).write(&frame.input).unwrap();
    }
    let done = direct(&program, &dataset, encoded(&grey), &["--warp"]);
    assert_eq!(done, (0, String::new()));
    let mut builtin = grey.clone();
    builtin.out_dir = dataset.with_file_name("grey-builtin");
    run_builtin("bilinear", &builtin).unwrap();
    for t in 0..FRAMES {
        let found = picture(&grey.out_dir.join(frame_file(t)));
        let d = largest(&found, &picture(&builtin.out_dir.join(frame_file(t))));
        assert!(d <= 1e-4, "one channel, frame {t}: {d}");
        worst = worst.max(d);
    }
    println!("largest difference to builtin:bilinear: {worst:e}");
}

#[test]
fn the_same_job_gives_the_same_bytes_with_any_number_of_passes() {
    let Some(program) = program() else { return };
    let dataset = clips("card-program-bytes", [48, 36], [24, 18]);
    let first = bytes(&run(
        &dataset,
        "first",
        &format!("{} --warp", quoted(&program)),
    ));
    let again = bytes(&run(
        &dataset,
        "again",
        &format!("{} --warp", quoted(&program)),
    ));
    assert!(first == again, "a second run wrote other bytes");
    let system = format!("{} --warp --passes 3", quoted(&program));
    let three = bytes(&run(&dataset, "three", &system));
    assert!(first == three, "3 passes wrote other bytes than 1");
}

#[test]
fn every_frame_has_a_time() {
    let Some(program) = program() else { return };
    let dataset = clips("card-program-times", [48, 36], [24, 18]);
    let out = run(&dataset, "run", &format!("{} --warp", quoted(&program)));
    let file = std::fs::read_to_string(out.join("out/result.json")).unwrap();
    let result: Value = serde_json::from_str(&file).unwrap();
    let times = result["frame_ms"].as_array().unwrap();
    assert_eq!(times.len(), FRAMES as usize, "{file}");
    for time in times {
        let ms = time.as_f64().unwrap();
        assert!(ms > 0.0 && ms.is_finite(), "{file}");
    }
    let notes = result["notes"].as_str().unwrap();
    assert!(
        notes.contains("adapter: ") && notes.contains("driver "),
        "{notes}"
    );
    println!("{notes}");
}

#[test]
fn no_card_is_used_without_being_named() {
    let Some(program) = program() else { return };
    let dataset = clips("card-program-unnamed", [24, 18], [12, 9]);
    let job = job(&dataset, "out");
    for (flags, part) in [
        (&[][..], "--warp or --adapter"),
        (
            &["--adapter", "no such card"][..],
            "Microsoft Basic Render Driver",
        ),
    ] {
        let (code, message) = direct(&program, &dataset, encoded(&job), flags);
        assert_eq!(code, 1, "{message}");
        assert_eq!(message.lines().count(), 1, "{message}");
        assert!(message.contains(part), "{message}");
        assert!(!job.out_dir.exists(), "{flags:?}: something was written");
    }
}

#[test]
fn a_bad_job_or_input_ends_with_one_line() {
    let Some(program) = program() else { return };
    let dataset = clips("card-program-bad", [24, 18], [12, 9]);
    let good = job(&dataset, "out");

    let mut wrong_size = good.clone();
    wrong_size.in_size = [13, 9];
    // The third frame is cut short, so two frames are written before the program stops.
    let mut damaged = good.clone();
    let mut npy = std::fs::read(&damaged.frames[2].input).unwrap();
    npy.pop();
    damaged.frames[2].input = dataset.with_file_name("damaged.npy");
    std::fs::write(&damaged.frames[2].input, npy).unwrap();
    let truncated = &encoded(&good)[..encoded(&good).len() / 2];

    for (name, content, part) in [
        ("size", encoded(&wrong_size), "in_size"),
        ("npy", encoded(&damaged), "damaged.npy"),
        ("json", truncated.to_string(), "job file"),
    ] {
        let _ = std::fs::remove_dir_all(&good.out_dir);
        let (code, message) = direct(&program, &dataset, content, &["--warp"]);
        assert_eq!(code, 1, "{name}: {message}");
        assert_eq!(message.lines().count(), 1, "{name}: {message}");
        assert!(message.contains(part), "{name}: {message}");
        assert!(!good.out_dir.join("result.json").exists(), "{name}");
    }
}

#[test]
fn a_folder_with_a_space_and_an_umlaut_works() {
    let Some(program) = program() else { return };
    let dataset = clips("card-program Käfer folder", [24, 18], [12, 9]);
    let out = run(&dataset, "run ü", &format!("{} --warp", quoted(&program)));
    assert!(out.join("out").join(frame_file(FRAMES - 1)).is_file());

    // The same letters as JSON escapes, which the harness does not write.
    let job = job(&dataset, "escaped ü 𝄞");
    let content = encoded(&job)
        .replace('ä', "\\u00e4")
        .replace('ü', "\\u00fc")
        .replace('𝄞', "\\ud834\\udd1e");
    assert!(content.is_ascii());
    let done = direct(&program, &dataset, content, &["--warp"]);
    assert_eq!(done, (0, String::new()));
    assert!(job.out_dir.join("result.json").is_file());
}

#[test]
fn time_compares_one_pass_with_one_and_with_fifty() {
    let Some(program) = program() else { return };
    let dataset = clips("card-program-time", [96, 72], [48, 36]);
    let one = format!("{} --warp --passes 1", quoted(&program));
    for passes in [1, 50] {
        let other = format!("{} --warp --passes {passes}", quoted(&program));
        let out = dataset.with_file_name(format!("time-{passes}"));
        let done = gtbench(&[
            "time",
            "--dataset",
            text(&dataset),
            "--sequence",
            "s",
            "--a",
            &one,
            "--b",
            &other,
            "--rounds",
            "6",
            "--out",
            text(&out),
        ]);
        assert_eq!(done, (0, String::new()));
        let file = std::fs::read_to_string(out.join("timing.json")).unwrap();
        let record: Value = serde_json::from_str(&file).unwrap();
        assert_eq!(record["runs"].as_array().unwrap().len(), 24, "{file}");
        for what in ["frame", "wall"] {
            let c = &record[what];
            assert!(c.is_object(), "{what} is missing: {file}");
            println!(
                "1 against {passes}, {what}: a median {} ms, b median {} ms, b - a {}, faster {}",
                c["a"]["median_ms"], c["b"]["median_ms"], c["difference_ms"]["median"], c["faster"]
            );
        }
    }
}
