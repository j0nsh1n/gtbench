//! Small recipes, dataset folders and calls of the built tool for the dataset, harness and command-line tests.

#![allow(dead_code, reason = "each test program uses a part of this module")]

// Spelled out, because this file is a test program of its own as well.
#[path = "dataset_fixture/fakes.rs"]
pub mod fakes;

use gtbench::dataset::build;
use gtbench::harness::{frame_file, make_job};
use gtbench::image::{Image, Transfer};
use gtbench::manifest::Manifest;
use gtbench::npy::Npy;
use gtbench::recipe::Recipe;
use gtbench::sut::run_builtin;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// One still with two operators and one jittered, noisy sequence of 4 frames.
pub fn tiny() -> Value {
    json!({
        "schema": "gtbench.recipe/1",
        "seed": "0x5eed",
        "stills": [{
            "id": "ramp",
            "source": {
                "kind": "scene",
                "scene": { "width": 20, "height": 12, "layers": [{
                    "shape": { "kind": "plane" },
                    "texture": { "kind": "gradient", "length": 40, "from": 0.1, "to": 0.9 }
                }] },
                "frame": 0,
                "samples": 4
            },
            "ops": [
                { "op": "gaussian_noise", "sigma": 0.05 },
                { "op": "impulse_noise", "p": 0.1, "kind": "salt_pepper" }
            ]
        }],
        "sequences": [{
            "id": "disk",
            "scene": { "width": 32, "height": 24, "layers": disk_layers([10, 12], 6) },
            "frames": 4,
            "ref_samples": 8,
            "in_width": 16,
            "in_height": 12,
            "jitter_period": 4,
            "input_ops": [{ "op": "gaussian_noise", "sigma": 0.02 }]
        }]
    })
}

/// A bright textured disk that crosses a dark textured background by 3 pixels per frame.
pub fn disk_layers(center: [i32; 2], radius: i32) -> Value {
    json!([
        {
            "shape": { "kind": "plane" },
            "texture": { "kind": "value_noise", "cell": 2, "seed": 1, "lo": 0.1, "hi": 0.35 }
        },
        {
            "shape": { "kind": "disk", "radius": radius },
            "texture": { "kind": "value_noise", "cell": 3, "seed": 2, "lo": 0.7, "hi": 0.95 },
            "motion": { "center": center, "velocity": [3, 0] }
        }
    ])
}

/// One plane without motion.
pub fn plane(texture: Value) -> Value {
    json!([{ "shape": { "kind": "plane" }, "texture": texture }])
}

/// A recipe with the one sequence `s`: input frames of half the size, no input operators.
pub fn sequence(size: [usize; 2], frames: u32, samples: u32, jitter: u32, layers: Value) -> Value {
    json!({
        "schema": "gtbench.recipe/1",
        "seed": "0x1",
        "sequences": [{
            "id": "s",
            "scene": { "width": size[0], "height": size[1], "layers": layers },
            "frames": frames,
            "ref_samples": samples,
            "in_width": size[0] / 2,
            "in_height": size[1] / 2,
            "jitter_period": jitter,
            "input_ops": []
        }]
    })
}

pub fn parse(recipe: &Value) -> Recipe {
    Recipe::parse(&recipe.to_string(), "test.json").unwrap()
}

/// A new empty folder; every test names its own.
pub fn folder(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    if dir.exists() {
        std::fs::remove_dir_all(&dir).unwrap();
    }
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The dataset of `recipe`, written to `dataset` in a new folder.
pub fn written(name: &str, recipe: &Value) -> PathBuf {
    let dir = folder(name).join("dataset");
    build(&parse(recipe), Path::new(""))
        .unwrap()
        .write(&dir)
        .unwrap();
    dir
}

/// What a built-in system makes of the first sequence, in linear light.
pub fn upscaled(dataset: &Path, system: &str) -> Vec<Image> {
    let entry = &Manifest::read(dataset).unwrap().sequences[0];
    let out = dataset.with_file_name(format!("out-{}", system.replace(':', "-")));
    let job = make_job(dataset, entry, &out).unwrap();
    run_builtin(system, &job).unwrap();
    (0..entry.frames)
        .map(|t| picture(&out.join(frame_file(t))))
        .collect()
}

/// The frames in `ref` or `in` of the first sequence.
pub fn frames(dataset: &Path, which: &str) -> Vec<Image> {
    let entry = &Manifest::read(dataset).unwrap().sequences[0];
    let dir = dataset.join(format!("sequences/{}/{which}", entry.id));
    (0..entry.frames)
        .map(|t| picture(&dir.join(frame_file(t))))
        .collect()
}

pub fn picture(path: &Path) -> Image {
    Npy::read(path)
        .unwrap()
        .into_image(Transfer::Linear)
        .unwrap()
}

/// Root mean square difference over the pixels that `keep` names.
pub fn rms(a: &Image, b: &Image, keep: impl Fn(usize, usize) -> bool) -> f64 {
    let (mut sum, mut n) = (0.0, 0u32);
    for y in 0..a.height {
        for x in (0..a.width).filter(|&x| keep(x, y)) {
            for c in 0..a.channels {
                sum += f64::from(a.get(x, y, c) - b.get(x, y, c)).powi(2);
                n += 1;
            }
        }
    }
    assert!(n > 0, "no pixel to compare");
    (sum / f64::from(n)).sqrt()
}

pub fn text(path: &Path) -> &str {
    path.to_str().unwrap()
}

/// The built tool, not started yet.
pub fn tool(args: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_gtbench"));
    command.args(args);
    command
}

/// Runs the built tool and returns its exit code and what it wrote to standard error.
pub fn gtbench(args: &[&str]) -> (i32, String) {
    outcome(tool(args).output().unwrap())
}

pub fn outcome(output: Output) -> (i32, String) {
    (
        output.status.code().unwrap(),
        String::from_utf8(output.stderr).unwrap(),
    )
}
