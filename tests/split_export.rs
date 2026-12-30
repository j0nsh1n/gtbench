//! The `purpose` field and what `export-training` writes, refuses and leaves alone
//! (SPEC.md sections 7, 8.1 and 10).

mod dataset_fixture;
mod split_fixture;

use dataset_fixture::{folder, gtbench, parse, text, tiny, tool, written};
use gtbench::dataset::build;
use gtbench::image::{Image, Transfer};
use gtbench::npy::Npy;
use gtbench::sha256;
use serde_json::{json, Value};
use split_fixture::{
    export_into, exported, flat, listing, made, marked, moving, noise, only, record, refused,
    sequences, still, stills, training, Ran,
};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Every file below `dir`, by its path with `/` separators.
fn files(dir: &Path) -> BTreeMap<String, Vec<u8>> {
    let mut found = BTreeMap::new();
    let mut open = vec![String::new()];
    while let Some(prefix) = open.pop() {
        for entry in std::fs::read_dir(dir.join(&prefix)).unwrap() {
            let entry = entry.unwrap();
            let name = format!("{prefix}{}", entry.file_name().to_str().unwrap());
            if entry.path().is_dir() {
                open.push(format!("{name}/"));
            } else {
                found.insert(name, std::fs::read(entry.path()).unwrap());
            }
        }
    }
    found
}

fn manifest_text(dataset: &Path) -> String {
    std::fs::read_to_string(dataset.join("manifest.json")).unwrap()
}

fn manifest_hash(dataset: &Path) -> String {
    sha256::hex(manifest_text(dataset).as_bytes())
}

fn tiny_marked(purpose: &str) -> Value {
    let mut recipe = tiny();
    recipe["stills"][0]["purpose"] = json!(purpose);
    recipe["sequences"][0]["purpose"] = json!(purpose);
    recipe
}

// The hash is the one dataset_build.rs pins for this recipe.
#[test]
fn an_unmarked_recipe_writes_the_manifest_it_always_did() {
    let dir = written("purpose-none", &tiny());
    assert_eq!(
        manifest_hash(&dir),
        "1c8cdc6c9bf9c665d993b7d1f1f8f47c5aedb99c0995e9098d4508cda2319169"
    );
    assert!(!manifest_text(&dir).contains("purpose"));
}

#[test]
fn a_purpose_changes_no_sample() {
    let plain = files(&written("purpose-plain", &tiny()));
    for purpose in ["training", "test"] {
        let mut with = files(&written(
            &format!("purpose-{purpose}-bytes"),
            &tiny_marked(purpose),
        ));
        let manifest = String::from_utf8(with["manifest.json"].clone()).unwrap();
        let line = format!("\"purpose\": \"{purpose}\",");
        let kept: Vec<&str> = manifest.lines().filter(|l| l.trim() != line).collect();
        assert_eq!(manifest.lines().count(), kept.len() + 2);
        let without = format!("{}\n", kept.join("\n"));
        with.insert("manifest.json".to_string(), without.into_bytes());
        assert!(with == plain, "{purpose}");
    }
}

#[test]
fn a_wrong_purpose_names_the_file_and_the_field() {
    let dir = folder("purpose-words");
    let file = dir.join("recipe.json");
    let out = dir.join("dataset");
    for word in [
        json!("train"),
        json!("Training"),
        json!("test "),
        json!(""),
        json!(5),
    ] {
        for list in ["stills", "sequences"] {
            let mut recipe = tiny();
            recipe[list][0]["purpose"] = word.clone();
            std::fs::write(&file, recipe.to_string()).unwrap();
            let (code, message) = gtbench(&["gen", text(&file), "--out", text(&out)]);
            assert_eq!((code, message.lines().count()), (2, 1), "{message}");
            let field = format!("{list}[0].purpose");
            assert!(
                message.contains(&field) && message.contains(text(&file)),
                "{word}: {message}"
            );
            assert!(!out.exists());
        }
    }
}

#[test]
fn a_wrong_purpose_in_a_manifest_is_an_input_error() {
    let dir = folder("purpose-manifest");
    let data = made(
        &dir,
        "data",
        &stills(vec![training(still("a", only(flat(0.7))))]),
    );
    let test = made(&dir, "test", &stills(vec![still("t", only(flat(0.2)))]));
    let good = manifest_text(&data);
    std::fs::write(
        data.join("manifest.json"),
        good.replace("\"training\"", "\"train\""),
    )
    .unwrap();
    let ran = refused(&data, &[&test], 2);
    assert!(ran.err.contains("manifest.json"), "{ran:?}");
}

/// A `TEST` whose second test item is the one that matters.
fn two_items(dir: &Path, name: &str, filler: f64, color: f64) -> PathBuf {
    let recipe = stills(vec![
        still("s", only(flat(filler))),
        still("t", only(flat(color))),
    ]);
    made(dir, name, &recipe)
}

fn one_item(dir: &Path, name: &str, color: f64) -> PathBuf {
    let item = training(still("a", only(flat(color))));
    made(dir, name, &stills(vec![item]))
}

#[test]
fn every_test_dataset_is_compared_and_recorded_in_order() {
    let dir = folder("several");
    let first = two_items(&dir, "first", 0.1, 0.2);
    let second = two_items(&dir, "second", 0.3, 0.4);
    let both = [first.as_path(), second.as_path()];
    for (name, color, test) in [("in-first", 0.2, &first), ("in-second", 0.4, &second)] {
        let ran = refused(&one_item(&dir, name, color), &both, 1);
        let wanted = format!("test item \"t\" of {}", test.display());
        assert!(ran.line().contains(&wanted), "{ran:?}");
        assert!(ran.err.contains("test items: 4"), "{ran:?}");
    }
    let data = one_item(&dir, "neither", 0.6);
    for order in [[&first, &second], [&second, &first]] {
        let (out, ran) = exported(&data, &order.map(|p| p.as_path()));
        assert!(
            ran.out.contains("1 items copied") && ran.out.contains("test items: 4"),
            "{ran:?}"
        );
        let wanted = order.map(|p| json!({ "manifest_sha256": manifest_hash(p), "test_items": 2 }));
        assert_eq!(record(&out)["checked_against"], json!(wanted));
    }
}

#[test]
fn only_the_test_items_of_a_test_dataset_count() {
    let dir = folder("left-out");
    let test = made(
        &dir,
        "test",
        &stills(vec![
            training(still("x", only(flat(0.1)))),
            marked(still("y", only(flat(0.2))), "test"),
            still("z", only(flat(0.3))),
        ]),
    );
    let counts = "test items: 2, training items of TEST left out: 1";
    let (_, ran) = exported(&one_item(&dir, "like-x", 0.1), &[&test]);
    assert!(ran.out.contains(counts), "{ran:?}");
    for (name, color, item) in [("like-y", 0.2, "y"), ("like-z", 0.3, "z")] {
        let ran = refused(&one_item(&dir, name, color), &[&test], 1);
        assert!(
            ran.line().contains(&format!("test item \"{item}\"")),
            "{ran:?}"
        );
        assert!(ran.err.contains(counts), "{ran:?}");
    }
}

/// An input error: one line that holds all of `parts`.
#[track_caller]
fn assert_input_error(ran: &Ran, parts: &[&str]) {
    assert_eq!((ran.code, ran.err.lines().count()), (2, 1), "{ran:?}");
    for part in parts {
        assert!(ran.err.contains(part), "{part} is not in: {ran:?}");
    }
}

#[test]
fn a_test_dataset_without_test_items_is_an_input_error() {
    let dir = folder("bad-test");
    let data = one_item(&dir, "data", 0.6);
    let all_training = one_item(&dir, "all-training", 0.2);
    let empty = dir.join("empty-folder");
    std::fs::create_dir(&empty).unwrap();
    let other_schema = two_items(&dir, "schema", 0.1, 0.2);
    let manifest = manifest_text(&other_schema).replace("gtbench.manifest/1", "gtbench.manifest/9");
    std::fs::write(other_schema.join("manifest.json"), manifest).unwrap();

    let ran = refused(&data, &[&all_training], 2);
    assert_input_error(&ran, &[text(&all_training), "no test item"]);
    for bad in [&dir.join("missing"), &empty, &other_schema] {
        assert_input_error(&refused(&data, &[bad], 2), &["manifest.json"]);
    }

    let out = dir.join("out");
    let test = two_items(&dir, "test", 0.1, 0.2);
    let ran = split_fixture::run(&["export-training", text(&data), "--out", text(&out)]);
    assert_input_error(&ran, &["--not-in"]);
    let ran = split_fixture::run(&["export-training", text(&data), "--not-in", text(&test)]);
    assert_input_error(&ran, &["--out"]);
    assert!(!out.exists());
}

/// A dataset with truth maps, which no rule compares.
fn with_maps(dir: &Path, name: &str, color: f64) -> PathBuf {
    let item = training(moving("s", 2, only(flat(color))));
    made(dir, name, &sequences(vec![item]))
}

#[test]
fn a_damaged_file_is_an_input_error() {
    const MAP: &str = "sequences/s/truth_ref/mv_0001.npy";
    let damages: [(&str, fn(&Path)); 3] = [
        ("flipped", |dir| {
            let mut bytes = std::fs::read(dir.join(MAP)).unwrap();
            *bytes.last_mut().unwrap() ^= 1;
            std::fs::write(dir.join(MAP), bytes).unwrap();
        }),
        ("missing", |dir| {
            std::fs::remove_file(dir.join(MAP)).unwrap()
        }),
        ("leaving", |dir| {
            let manifest = manifest_text(dir).replace(MAP, "../mv_0001.npy");
            std::fs::write(dir.join("manifest.json"), manifest).unwrap();
        }),
    ];
    for (name, damage) in damages {
        for side in ["data", "test"] {
            let dir = folder(&format!("damage-{name}-{side}"));
            let data = with_maps(&dir, "data", 0.6);
            let test = two_items(&dir, "test", 0.1, 0.2);
            let test = if side == "test" {
                std::fs::remove_dir_all(&test).unwrap();
                let item = moving("s", 2, only(flat(0.2)));
                made(&dir, "test", &sequences(vec![item]))
            } else {
                test
            };
            damage(if side == "test" { &test } else { &data });
            assert_input_error(&refused(&data, &[&test], 2), &["mv_0001.npy"]);
        }
    }
}

#[test]
fn a_filled_folder_or_a_file_is_left_alone() {
    let dir = folder("filled");
    let data = one_item(&dir, "data", 0.6);
    let test = two_items(&dir, "test", 0.1, 0.2);
    let out = dir.join("out");
    std::fs::create_dir(&out).unwrap();
    std::fs::write(out.join("mine.txt"), "keep").unwrap();
    let ran = export_into(&data, &[&test], &out);
    assert_input_error(&ran, &[text(&out), "not empty"]);
    assert_eq!(listing(&out), ["mine.txt"]);
    assert_eq!(std::fs::read(out.join("mine.txt")).unwrap(), b"keep");

    let file = out.join("mine.txt");
    assert_input_error(&export_into(&data, &[&test], &file), &[text(&file)]);
    assert_eq!(std::fs::read(&file).unwrap(), b"keep");
}

/// The tiny recipe for training, and test scenes that share nothing with it.
fn tiny_and_test(name: &str) -> (PathBuf, PathBuf) {
    let dir = folder(name);
    let data = made(&dir, "dataset", &tiny_marked("training"));
    let test = two_items(&dir, "test", 0.1, 0.2);
    (data, test)
}

#[test]
fn the_export_is_the_dataset_and_its_record() {
    let (data, test) = tiny_and_test("copy");
    let (out, _) = exported(&data, &[&test]);
    let mut copied = files(&out);
    assert!(copied.remove("training.json").is_some());
    assert!(copied == files(&data));
    assert_eq!(gtbench(&["verify", text(&out)]).0, 0);
    assert_eq!(gtbench(&["verify", text(&out), "--regenerate"]).0, 0);
}

#[test]
fn only_listed_files_are_copied() {
    let (data, test) = tiny_and_test("stray");
    std::fs::create_dir(data.join("extra")).unwrap();
    std::fs::write(data.join("extra/a.npy"), "stray").unwrap();
    std::fs::write(data.join("training.json"), "old").unwrap();
    let (out, _) = exported(&data, &[&test]);
    assert!(!out.join("extra").exists());
    assert_eq!(record(&out)["schema"], "gtbench.training/1");
}

fn training_text(export: &Path) -> String {
    std::fs::read_to_string(export.join("training.json")).unwrap()
}

#[test]
fn the_record_has_the_keys_of_the_spec() {
    let dir = folder("record");
    let texture = |seed: u64| only(noise(seed, 3.0, 0.1, 0.9));
    let data = made(
        &dir,
        "data",
        &stills(vec![training(still("a", texture(5)))]),
    );
    let test = |name: &str, seed: u64| {
        let recipe = stills(vec![
            training(still("x", only(flat(0.1)))),
            still("t", texture(seed)),
            marked(still("u", only(flat(0.2))), "test"),
        ]);
        made(&dir, name, &recipe)
    };
    let (first, second) = (test("first", 6), test("second", 7));
    let (out, _) = exported(&data, &[&first, &second]);
    let found = record(&out);
    let score = found["closest"]["score"].as_f64().unwrap();
    assert!((0.0..0.7).contains(&score), "{found}");
    let near = found["closest"]["test_item"].as_str().unwrap();
    assert_eq!(found["closest"]["item"], "a");
    assert_eq!(near, "t");

    let entry = |p: &Path| {
        format!(
            "    {{\n      \"manifest_sha256\": \"{}\",\n      \"test_items\": 2\n    }}",
            manifest_hash(p)
        )
    };
    let head = format!(
        "{{\n  \"schema\": \"gtbench.training/1\",\n  \"manifest_sha256\": \"{}\",\n  \
         \"rules\": \"gtbench.split/2\",\n  \"checked_against\": [\n{},\n{}\n  ],\n  \"closest\": ",
        manifest_hash(&out),
        entry(&first),
        entry(&second)
    );
    let text = training_text(&out);
    assert!(text.starts_with(&head), "{text}");
    let tail = &text[head.len()..];
    let keys = ["\"score\"", "\"item\"", "\"test_item\""].map(|k| tail.find(k).unwrap());
    assert!(keys.is_sorted() && tail.ends_with("\n  }\n}\n"), "{text}");

    let (turned, _) = exported(&data, &[&second, &first]);
    let wanted =
        [&second, &first].map(|p| json!({ "manifest_sha256": manifest_hash(p), "test_items": 2 }));
    assert_eq!(record(&turned)["checked_against"], json!(wanted));

    // Flat pictures have nothing to compare.
    let flat_data = one_item(&dir, "flat", 0.6);
    let flat_test = two_items(&dir, "flat-test", 0.1, 0.2);
    let (out, _) = exported(&flat_data, &[&flat_test]);
    let text = training_text(&out);
    assert!(text.ends_with("  \"closest\": null\n}\n"), "{text}");
}

// Two items with different scores, in both orders: the record holds the higher one.
#[test]
fn the_closest_pair_is_the_one_with_the_highest_score() {
    let dir = folder("closest");
    let item = |id: &str| {
        let seed = if id == "a" { 5 } else { 8 };
        training(still(id, only(noise(seed, 3.0, 0.1, 0.9))))
    };
    let test = made(
        &dir,
        "test",
        &stills(vec![still("t", only(noise(6, 3.0, 0.1, 0.9)))]),
    );
    let closest = |name: &str, ids: &[&str]| {
        let data = made(&dir, name, &stills(ids.iter().map(|id| item(id)).collect()));
        record(&exported(&data, &[&test]).0)["closest"].clone()
    };
    let (a, b) = (closest("a", &["a"]), closest("b", &["b"]));
    let score = |c: &Value| c["score"].as_f64().unwrap();
    assert!(score(&a) != score(&b), "{a} {b}");
    let highest = if score(&a) > score(&b) { &a } else { &b };
    assert_eq!(&closest("ab", &["a", "b"]), highest);
    assert_eq!(&closest("ba", &["b", "a"]), highest);
}

/// Faint grey blocks as an `.npy` file that a recipe can name.
fn write_blocks(file: &Path, ground: f32, contrast: f32) {
    let blocks = Image::from_fn(64, 48, 1, Transfer::Srgb, |x, y, _| {
        let n = (x / 4 * 7 + y / 4 * 13 + (x / 4) * (y / 4) * 5) % 11;
        ground + contrast * (n as f32 / 10.0 - 0.5)
    });
    std::fs::write(file, Npy::from_image(&blocks).encode()).unwrap();
}

// Mean square detail 3.9e-6 read as linear light, 1.8e-5 read as sRGB; the floor is 1e-5.
#[test]
fn the_same_bytes_under_another_transfer_are_another_picture() {
    let dir = folder("transfer");
    write_blocks(&dir.join("test.npy"), 0.9, 0.02);
    write_blocks(&dir.join("mine.npy"), 0.88, 0.022);
    let item = |id: &str, file: &str, transfer: &str| {
        json!({
            "id": id,
            "source": { "kind": "npy", "path": file, "transfer": transfer },
            "ops": []
        })
    };
    let set = |name: &str, items: Vec<Value>| {
        let out = dir.join(name);
        build(&parse(&stills(items)), &dir)
            .unwrap()
            .write(&out)
            .unwrap();
        out
    };
    let data = set("data", vec![training(item("a", "mine.npy", "srgb"))]);
    let linear = set("linear", vec![item("l", "test.npy", "linear")]);
    let both = set(
        "both",
        vec![
            item("l", "test.npy", "linear"),
            item("s", "test.npy", "srgb"),
        ],
    );
    assert_eq!(
        record(&exported(&data, &[&linear]).0)["closest"],
        json!(null)
    );
    let ran = refused(&data, &[&both], 1);
    assert!(
        ran.line().contains(": similar, ") && ran.line().contains("test item \"s\""),
        "{ran:?}"
    );
}

#[test]
fn the_same_export_gives_the_same_bytes() {
    let (data, test) = tiny_and_test("repeat");
    let dir = data.parent().unwrap();
    let export = |dataset: &str, out: &str| {
        let status = tool(&["export-training", dataset, "--not-in", "test", "--out", out])
            .current_dir(dir)
            .output()
            .unwrap()
            .status;
        assert!(status.success());
        files(&dir.join(out))
    };
    let relative = export("dataset", "one");
    let absolute = export(text(&data), "two");
    assert!(relative == absolute);
    let record = String::from_utf8(relative["training.json"].clone()).unwrap();
    for part in [dir.to_str().unwrap(), "repeat", text(&test)] {
        assert!(!record.contains(part), "{part} is in: {record}");
    }
}
