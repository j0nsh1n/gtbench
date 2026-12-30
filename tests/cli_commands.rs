//! The command-line tool from outside: exit codes and messages (SPEC.md section 10).

mod dataset_fixture;

use dataset_fixture::{folder, gtbench, text, tiny, tool};
use std::path::PathBuf;

/// Writes a recipe file into a new folder; returns the file and where its dataset goes.
fn recipe_file(name: &str, recipe: &serde_json::Value) -> (PathBuf, PathBuf) {
    let dir = folder(name);
    let file = dir.join("recipe.json");
    std::fs::write(&file, recipe.to_string()).unwrap();
    (file, dir.join("dataset"))
}

/// A usage or input error: exit code 2 and one line that holds all `parts`.
fn assert_input_error(args: &[&str], parts: &[&str]) {
    let (code, message) = gtbench(args);
    assert_eq!(code, 2, "{args:?}: {message}");
    assert_eq!(message.lines().count(), 1, "{message}");
    for part in parts {
        assert!(message.contains(part), "{part} is not in: {message}");
    }
}

#[test]
fn a_dataset_is_made_checked_and_found_changed() {
    let (file, dir) = recipe_file("cli-verify", &tiny());
    let done = (0, String::new());
    assert_eq!(gtbench(&["gen", text(&file), "--out", text(&dir)]), done);
    assert_eq!(gtbench(&["verify", text(&dir)]), done);
    assert_eq!(gtbench(&["verify", text(&dir), "--regenerate"]), done);

    let manifest = dir.join("manifest.json");
    let fresh = std::fs::read_to_string(&manifest).unwrap();
    let at = fresh.rfind("\"0x5eed\"").unwrap();
    let reseeded = format!("{}\"0x5eee\"{}", &fresh[..at], &fresh[at + 8..]);
    std::fs::write(&manifest, reseeded).unwrap();
    assert_eq!(gtbench(&["verify", text(&dir)]).0, 0);
    assert_eq!(gtbench(&["verify", text(&dir), "--regenerate"]).0, 1);
    std::fs::write(&manifest, fresh).unwrap();

    let name = "stills/ramp/degraded.npy";
    let mut bytes = std::fs::read(dir.join(name)).unwrap();
    bytes[200] ^= 1;
    std::fs::write(dir.join(name), bytes).unwrap();
    let (code, message) = gtbench(&["verify", text(&dir)]);
    assert_eq!((code, message.lines().count()), (1, 1), "{message}");
    assert!(message.contains(name), "{message}");
}

#[test]
fn gen_leaves_a_filled_folder_alone() {
    let (file, dir) = recipe_file("cli-filled", &tiny());
    std::fs::create_dir(&dir).unwrap();
    std::fs::write(dir.join("mine.txt"), "keep").unwrap();
    assert_input_error(
        &["gen", text(&file), "--out", text(&dir)],
        &[text(&dir), "not empty"],
    );
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
}

#[test]
fn a_bad_recipe_names_the_file_and_the_field() {
    let mut recipe = tiny();
    recipe["stills"][0]["ops"][0]["sigma"] = "loud".into();
    let (file, dir) = recipe_file("cli-bad-recipe", &recipe);
    assert_input_error(
        &["gen", text(&file), "--out", text(&dir)],
        &[text(&file), "stills[0].ops[0].sigma"],
    );
    assert!(!dir.exists());
}

#[test]
fn wrong_usage_is_explained() {
    for (args, part) in [
        (&[][..], "no command"),
        (&["make"], "\"make\""),
        (&["gen", "r.json"], "--out"),
        (&["gen", "--out", "d"], "RECIPE"),
        (&["gen", "r.json", "--out"], "--out needs a value"),
        (&["gen", "a.json", "b.json", "--out", "d"], "\"b.json\""),
        (&["verify", "d", "--quick"], "--quick"),
        (&["verify", "d", "--max-age", "3"], "--max-age"),
        (&["verify", "d", "--regenerate", "--regenerate"], "twice"),
        (&["verify", "no-such-folder"], "no-such-folder"),
        (&["run", "--out", "r"], "--builtin"),
        (&["run", "--builtin", "a", "--sut", "b"], "one of"),
        (&["run", "--builtin", "nearest", "--gpu"], "--gpu"),
        (
            &["temporal", "--dataset", "d", "--sequence", "s"],
            "--outputs",
        ),
        (
            &[
                "temporal",
                "--dataset",
                "d",
                "--sequence",
                "s",
                "--outputs",
                "o",
                "--window",
                "x",
            ],
            "--window",
        ),
        (
            &["sut", "nearest", "--job", "no-such-job.json"],
            "no-such-job.json",
        ),
    ] {
        assert_input_error(args, &[part]);
    }
}

#[test]
fn an_unknown_sequence_or_system_is_an_input_error() {
    let (file, dir) = recipe_file("cli-unknown", &tiny());
    assert_eq!(gtbench(&["gen", text(&file), "--out", text(&dir)]).0, 0);
    let out = dir.with_file_name("run");
    let run = |id, name| {
        [
            "run",
            "--dataset",
            text(&dir),
            "--sequence",
            id,
            "--builtin",
            name,
            "--out",
            text(&out),
        ]
    };
    assert_input_error(&run("ball", "nearest"), &["\"ball\"", "disk"]);
    assert_input_error(&run("disk", "fsr"), &["\"fsr\"", "lanczos3"]);
    assert!(!out.exists());
}

#[test]
fn help_lists_every_command() {
    let output = tool(&["help"]).output().unwrap();
    assert!(output.status.success());
    let shown = String::from_utf8(output.stdout).unwrap();
    for usage in [
        "gen RECIPE",
        "verify DIR",
        "temporal --dataset",
        "run --dataset",
        "sut NAME",
    ] {
        assert!(shown.contains(&format!("gtbench {usage}")), "{usage}");
    }
}
