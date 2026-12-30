//! Tiny recipes and calls of `export-training` for the split tests.

#![allow(dead_code, reason = "each test program uses a part of this module")]

use crate::dataset_fixture::{parse, text, tool};
use gtbench::dataset::build;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

pub fn flat(color: f64) -> Value {
    json!({ "kind": "flat", "color": color })
}

pub fn noise(seed: u64, cell: f64, lo: f64, hi: f64) -> Value {
    json!({ "kind": "value_noise", "cell": cell, "seed": seed, "lo": lo, "hi": hi })
}

/// The one layer of a picture without movement.
pub fn only(texture: Value) -> Value {
    json!([{ "shape": { "kind": "plane" }, "texture": texture }])
}

/// A still of frame 0 of a 32 x 24 scene without operators.
pub fn still(id: &str, layers: Value) -> Value {
    json!({
        "id": id,
        "source": {
            "kind": "scene",
            "scene": { "width": 32, "height": 24, "layers": layers },
            "frame": 0,
            "samples": 1
        },
        "ops": []
    })
}

/// A sequence of a 32 x 24 scene with 16 x 12 input frames and no jitter or operators.
pub fn moving(id: &str, frames: u32, layers: Value) -> Value {
    json!({
        "id": id,
        "scene": { "width": 32, "height": 24, "layers": layers },
        "frames": frames,
        "ref_samples": 1,
        "in_width": 16,
        "in_height": 12,
        "jitter_period": 0,
        "input_ops": []
    })
}

/// The same item marked with `purpose`.
pub fn marked(mut item: Value, purpose: &str) -> Value {
    item["purpose"] = json!(purpose);
    item
}

pub fn training(item: Value) -> Value {
    marked(item, "training")
}

pub fn recipe(seed: &str, stills: Vec<Value>, sequences: Vec<Value>) -> Value {
    json!({
        "schema": "gtbench.recipe/1",
        "seed": seed,
        "stills": stills,
        "sequences": sequences
    })
}

pub fn stills(items: Vec<Value>) -> Value {
    recipe("0x1", items, Vec::new())
}

pub fn sequences(items: Vec<Value>) -> Value {
    recipe("0x1", Vec::new(), items)
}

/// Writes the dataset of `recipe` to `dir/name`.
pub fn made(dir: &Path, name: &str, recipe: &Value) -> PathBuf {
    let out = dir.join(name);
    build(&parse(recipe), Path::new(""))
        .unwrap()
        .write(&out)
        .unwrap();
    out
}

/// What one call of the tool did.
#[derive(Debug)]
pub struct Ran {
    pub code: i32,
    pub out: String,
    pub err: String,
}

impl Ran {
    /// The one line of a refusal on standard output.
    #[track_caller]
    pub fn line(&self) -> &str {
        assert_eq!(self.code, 1, "{self:?}");
        assert_eq!(self.out.lines().count(), 1, "{self:?}");
        self.out.trim_end()
    }
}

pub fn run(args: &[&str]) -> Ran {
    let output = tool(args).output().unwrap();
    Ran {
        code: output.status.code().unwrap(),
        out: String::from_utf8(output.stdout).unwrap(),
        err: String::from_utf8(output.stderr).unwrap(),
    }
}

pub fn export_into(data: &Path, tests: &[&Path], out: &Path) -> Ran {
    let mut args = vec!["export-training", text(data)];
    for test in tests {
        args.extend(["--not-in", text(test)]);
    }
    args.extend(["--out", text(out)]);
    run(&args)
}

pub fn listing(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    names
}

/// Runs an export that must not succeed, once into a missing folder and once into an empty
/// one, and checks that nothing was written either time.
#[track_caller]
pub fn refused(data: &Path, tests: &[&Path], code: i32) -> Ran {
    static CALLS: AtomicU32 = AtomicU32::new(0);
    let call = CALLS.fetch_add(1, Ordering::Relaxed);
    let parent = data.with_file_name(format!("nothing-{call}"));
    std::fs::create_dir(&parent).unwrap();

    let first = export_into(data, tests, &parent.join("absent"));
    assert_eq!(first.code, code, "{first:?}");
    assert!(listing(&parent).is_empty(), "{:?}", listing(&parent));

    let empty = parent.join("empty");
    std::fs::create_dir(&empty).unwrap();
    let second = export_into(data, tests, &empty);
    assert_eq!(second.code, code, "{second:?}");
    assert_eq!(listing(&parent), ["empty"]);
    assert!(listing(&empty).is_empty(), "{:?}", listing(&empty));
    first
}

/// Runs an export that must succeed, into a new folder beside `data`; returns that folder.
#[track_caller]
pub fn exported(data: &Path, tests: &[&Path]) -> (PathBuf, Ran) {
    static CALLS: AtomicU32 = AtomicU32::new(0);
    let call = CALLS.fetch_add(1, Ordering::Relaxed);
    let out = data.with_file_name(format!("export-{call}"));
    let ran = export_into(data, tests, &out);
    assert_eq!(ran.code, 0, "{ran:?}");
    (out, ran)
}

pub fn record(export: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(export.join("training.json")).unwrap()).unwrap()
}
