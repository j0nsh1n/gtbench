//! The five rules that refuse an item for training (SPEC.md section 8.1).

mod dataset_fixture;
mod split_fixture;

use dataset_fixture::{folder, parse, picture};
use gtbench::dataset::build;
use gtbench::image::{Image, Transfer};
use gtbench::npy::Npy;
use gtbench::recipe::Recipe;
use serde_json::{json, Value};
use split_fixture::{
    exported, flat, made, marked, moving, noise, only, recipe, record, refused, sequences, still,
    stills, training, Ran,
};
use std::path::{Path, PathBuf};

/// `DATASET` and one `TEST`, made from two recipes into a folder of their own.
fn pair(name: &str, data: &Value, test: &Value) -> (PathBuf, PathBuf) {
    let dir = folder(name);
    (made(&dir, "data", data), made(&dir, "test", test))
}

/// The one refusal of `data` against `test`, which must name `rule`.
#[track_caller]
fn assert_refused(name: &str, data: &Value, test: &Value, rule: &str) -> String {
    let (data, test) = pair(name, data, test);
    let ran = refused(&data, &[&test], 1);
    let line = ran.line();
    assert!(line.contains(&format!(": {rule}, ")), "{line}");
    line.to_string()
}

#[track_caller]
fn assert_passes(name: &str, data: &Value, test: &Value) -> Value {
    let (data, test) = pair(name, data, test);
    record(&exported(&data, &[&test]).0)
}

fn same_bytes(a: &Path, b: &Path, file: &str) -> bool {
    std::fs::read(a.join(file)).unwrap() == std::fs::read(b.join(file)).unwrap()
}

#[test]
fn an_item_not_marked_training_is_refused() {
    let test = stills(vec![still("t", only(flat(0.2)))]);
    let item = still("a", only(flat(0.7)));
    for (name, data) in [
        ("purpose-unmarked", item.clone()),
        ("purpose-test", marked(item.clone(), "test")),
    ] {
        let line = assert_refused(name, &stills(vec![data]), &test, "purpose");
        assert_eq!(line, "a: purpose, not marked \"training\"");
    }
    assert_passes("purpose-training", &stills(vec![training(item)]), &test);
}

#[test]
fn while_one_item_fails_purpose_no_other_rule_is_tried() {
    let layers = only(noise(7, 2.0, 0.1, 0.9));
    let test = stills(vec![still("t", layers.clone())]);
    let a = still("a", only(flat(0.7)));
    let b = training(still("b", layers));

    let (data, against) = pair("purpose-first", &stills(vec![a.clone(), b.clone()]), &test);
    let ran = refused(&data, &[&against], 1);
    assert!(ran.line().starts_with("a: purpose, "), "{ran:?}");
    assert!(
        ran.err.contains("the other rules were not tried"),
        "{ran:?}"
    );

    let both = stills(vec![training(a), b]);
    let line = assert_refused("purpose-done", &both, &test, "scene");
    assert!(line.starts_with("b: "), "{line}");
}

#[test]
fn the_first_rule_that_applies_is_the_one_named() {
    let mut item = moving("s", 2, only(noise(7, 2.0, 0.1, 0.9)));
    item["input_ops"] = json!([{ "op": "gaussian_noise", "sigma": 0.05 }]);
    let test = sequences(vec![item.clone()]);
    let line = assert_refused("order", &sequences(vec![training(item)]), &test, "scene");
    assert!(line.starts_with("s: scene, the same layers as test item \"s\" of "));
}

#[test]
fn the_same_layers_are_the_same_scene_whatever_else_differs() {
    let base = moving("t", 2, only(flat(0.4)));
    let test = sequences(vec![base.clone()]);
    let changed = |change: fn(&mut Value)| {
        let mut item = base.clone();
        change(&mut item);
        sequences(vec![training(item)])
    };
    let mut reseeded = sequences(vec![training(base.clone())]);
    reseeded["seed"] = json!("0x2");
    for (name, data) in [
        ("scene-id", changed(|i| i["id"] = json!("other"))),
        ("scene-seed", reseeded),
        ("scene-size", changed(|i| i["scene"]["width"] = json!(40))),
        ("scene-frames", changed(|i| i["frames"] = json!(3))),
        ("scene-samples", changed(|i| i["ref_samples"] = json!(4))),
        ("scene-jitter", changed(|i| i["jitter_period"] = json!(4))),
        ("scene-input", changed(|i| i["in_width"] = json!(8))),
        (
            "scene-ops",
            changed(|i| i["input_ops"] = json!([{ "op": "gaussian_noise", "sigma": 0.1 }])),
        ),
    ] {
        assert_refused(name, &data, &test, "scene");
    }
}

#[test]
fn layers_are_compared_as_read() {
    let dir = folder("scene-spelling");
    let spelled = |name: &str, purpose: &str, layer: &str| {
        let text = format!(
            r#"{{"schema": "gtbench.recipe/1", "seed": "0x1", "stills": [{{"id": "a", {purpose}
                "source": {{"kind": "scene", "frame": 0, "samples": 1,
                    "scene": {{"width": 16, "height": 12, "layers": [{layer}]}}}},
                "ops": []}}]}}"#
        );
        let out = dir.join(name);
        build(&Recipe::parse(&text, "r.json").unwrap(), Path::new(""))
            .unwrap()
            .write(&out)
            .unwrap();
        out
    };
    let data = spelled(
        "data",
        r#""purpose": "training","#,
        r#"{"texture": {"color": [0.5, 0.5, 0.5], "kind": "flat"}, "shape": {"kind": "plane"}}"#,
    );
    let test = spelled(
        "test",
        "",
        r#"{"shape": {"kind": "plane"}, "texture": {"kind": "flat", "color": 0.5}}"#,
    );
    let ran = refused(&data, &[&test], 1);
    assert!(ran.line().starts_with("a: scene, "), "{ran:?}");
}

/// Three shapes over a plane, all so faint that rule 5 has no detail to compare.
fn faint_layers() -> Value {
    let rect = |color: f64, x: i32| {
        json!({
            "shape": { "kind": "rect", "half_width": 6, "half_height": 6 },
            "texture": flat(color),
            "motion": { "center": [x, 12], "velocity": [1, 0] }
        })
    };
    json!([
        { "shape": { "kind": "plane" }, "texture": flat(0.4) },
        rect(0.401, 12),
        rect(0.402, 18),
        {
            "shape": { "kind": "disk", "radius": 4 },
            "texture": flat(0.403),
            "motion": { "center": [26, 6] }
        }
    ])
}

#[test]
fn layers_that_differ_in_any_value_are_another_scene() {
    let at_frame_1 = |id: &str, layers: Value| {
        let mut item = still(id, layers);
        item["source"]["frame"] = json!(1);
        item
    };
    let test = stills(vec![at_frame_1("t", faint_layers())]);
    let changed = |change: fn(&mut Value)| {
        let mut layers = faint_layers();
        change(&mut layers);
        stills(vec![training(at_frame_1("t", layers))])
    };
    for (name, data) in [
        (
            "twin-colour",
            changed(|l| l[0]["texture"]["color"] = json!(0.41)),
        ),
        (
            "twin-order",
            changed(|l| l.as_array_mut().unwrap().swap(1, 2)),
        ),
        (
            "twin-velocity",
            changed(|l| l[1]["motion"]["velocity"] = json!([2, 0])),
        ),
        (
            "twin-radius",
            changed(|l| l[3]["shape"]["radius"] = json!(5)),
        ),
        (
            "twin-layer",
            changed(|l| {
                let top = json!({
                    "shape": { "kind": "rect", "half_width": 3, "half_height": 3 },
                    "texture": flat(0.404),
                    "motion": { "center": [6, 18] }
                });
                l.as_array_mut().unwrap().push(top);
            }),
        ),
    ] {
        assert_passes(name, &data, &test);
    }
}

#[test]
fn a_shared_noise_seed_is_refused() {
    let test = stills(vec![still("t", only(noise(7, 2.0, 0.5, 0.5002)))]);
    let item = |seed: u64| {
        let layers = json!([
            { "shape": { "kind": "plane" }, "texture": flat(0.2) },
            {
                "shape": { "kind": "disk", "radius": 8 },
                "texture": noise(seed, 5.0, 0.7, 0.7002),
                "motion": { "center": [16, 12], "velocity": [2, 1] }
            }
        ]);
        stills(vec![training(still("a", layers))])
    };
    let line = assert_refused("seed-shared", &item(7), &test, "random");
    assert!(line.contains("test item \"t\"") && line.ends_with("(texture seed 7)"));
    assert_passes("seed-other", &item(8), &test);
}

/// A flat still with operators.
fn worked(id: &str, color: f64, ops: Value) -> Value {
    let mut item = still(id, only(flat(color)));
    item["ops"] = ops;
    item
}

fn gaussian() -> Value {
    json!({ "op": "gaussian_noise", "sigma": 0.001 })
}

#[test]
fn a_shared_stream_key_is_refused() {
    let test = stills(vec![worked("n", 0.4, json!([gaussian()]))]);
    let data = |seed: &str, id: &str, ops: Value| {
        recipe(seed, vec![training(worked(id, 0.45, ops))], Vec::new())
    };
    let line = assert_refused(
        "key-shared",
        &data("0x1", "n", json!([gaussian()])),
        &test,
        "random",
    );
    assert!(line.contains("(stream key "), "{line}");
    let clip = json!({ "op": "clip", "lo": 0, "hi": 1 });
    for (name, data) in [
        ("key-id", data("0x1", "m", json!([gaussian()]))),
        ("key-seed", data("0x2", "n", json!([gaussian()]))),
        ("key-index", data("0x1", "n", json!([clip, gaussian()]))),
        ("key-none", data("0x1", "n", json!([]))),
    ] {
        assert_passes(name, &data, &test);
    }
}

#[test]
fn a_key_is_shared_by_operators_of_the_same_purpose() {
    let test = stills(vec![worked("a", 0.4, json!([gaussian()]))]);
    let ramp = json!({ "op": "sigma_ramp_noise", "sigma_left": 0.001, "sigma_right": 0.001 });
    let data = stills(vec![training(worked("a", 0.45, json!([ramp])))]);
    assert_refused("key-ramp", &data, &test, "random");

    let mut item = moving("a", 2, only(flat(0.45)));
    item["input_ops"] = json!([gaussian()]);
    let data = sequences(vec![training(item)]);
    assert_refused("key-sequence", &data, &test, "random");

    let shot = json!({ "op": "poisson_noise", "peak": 1_000_000 });
    let data = stills(vec![training(worked("a", 0.45, json!([shot])))]);
    assert_passes("key-shot", &data, &test);
}

/// A 16 x 12 still of the given layers.
fn small(id: &str, layers: Value) -> Value {
    let mut item = still(id, layers);
    item["source"]["scene"]["width"] = json!(16);
    item["source"]["scene"]["height"] = json!(12);
    item
}

#[test]
fn a_picture_with_the_same_bytes_is_refused() {
    let test = stills(vec![small("t", only(flat(0.4)))]);
    let layers = json!([
        { "shape": { "kind": "plane" }, "texture": flat(0.4) },
        {
            "shape": { "kind": "rect", "half_width": 3, "half_height": 3 },
            "texture": flat(0.4),
            "motion": { "center": [8, 6] }
        }
    ]);
    let data = stills(vec![training(small("a", layers))]);
    assert_refused("picture-equal", &data, &test, "picture");

    let other = stills(vec![training(small("a", only(flat(0.41))))]);
    assert_passes("picture-other", &other, &test);
}

// One f32 step changes the array but not its 16-bit view.
#[test]
fn an_equal_view_alone_is_refused() {
    let step = f64::from(f32::from_bits(0.4f32.to_bits() + 1));
    let (data, test) = pair(
        "picture-view",
        &stills(vec![training(small("a", only(flat(step))))]),
        &stills(vec![small("a", only(flat(0.4)))]),
    );
    assert!(!same_bytes(&data, &test, "stills/a/clean.npy"));
    assert!(same_bytes(&data, &test, "stills/a/clean.png"));
    let ran = refused(&data, &[&test], 1);
    assert!(ran.line().starts_with("a: picture, "), "{ran:?}");
}

#[test]
fn damaged_pictures_and_input_frames_count() {
    let clip = json!([{ "op": "clip", "lo": 0, "hi": 0.5 }]);
    let (data, test) = pair(
        "picture-degraded",
        &stills(vec![training(worked("a", 0.8, clip.clone()))]),
        &stills(vec![worked("a", 0.9, clip.clone())]),
    );
    assert!(!same_bytes(&data, &test, "stills/a/clean.npy"));
    assert!(same_bytes(&data, &test, "stills/a/degraded.npy"));
    assert!(refused(&data, &[&test], 1).line().contains(": picture, "));

    let clipped = |color: f64| {
        let mut item = moving("s", 2, only(flat(color)));
        item["input_ops"] = clip.clone();
        item
    };
    let (data, test) = pair(
        "picture-input",
        &sequences(vec![training(clipped(0.8))]),
        &sequences(vec![clipped(0.9)]),
    );
    assert!(!same_bytes(&data, &test, "sequences/s/ref/0000.npy"));
    assert!(same_bytes(&data, &test, "sequences/s/in/0000.npy"));
    assert!(refused(&data, &[&test], 1).line().contains(": picture, "));
}

// The centres meet at 11 in frame 1, which rule 5 does not look at in 5 frames.
#[test]
fn every_frame_counts_for_the_picture_rule() {
    let wave = |x: i32, step: i32| {
        let layers = json!([{
            "shape": { "kind": "plane" },
            "texture": { "kind": "sine", "period": 100, "lo": 0.5, "hi": 0.5002 },
            "motion": { "center": [x, 12], "velocity": [step, 0] }
        }]);
        moving("s", 5, layers)
    };
    let (data, test) = pair(
        "picture-frame",
        &sequences(vec![training(wave(12, -1))]),
        &sequences(vec![wave(10, 1)]),
    );
    assert!(same_bytes(&data, &test, "sequences/s/ref/0001.npy"));
    for frame in [0, 2, 4] {
        let file = format!("sequences/s/ref/{frame:04}.npy");
        assert!(!same_bytes(&data, &test, &file), "{file}");
    }
    assert!(refused(&data, &[&test], 1).line().contains(": picture, "));
}

// Their truth maps are byte for byte the same, and are not pictures.
#[test]
fn truth_maps_are_not_pictures() {
    let data = sequences(vec![training(moving("s", 3, only(flat(0.5))))]);
    let test = sequences(vec![moving("s", 3, only(flat(0.4)))]);
    assert_passes("picture-maps", &data, &test);
}

/// A checker square over a flat ground.
fn square(ground: f64, start: i32, step: i32) -> Value {
    json!([
        { "shape": { "kind": "plane" }, "texture": flat(ground) },
        {
            "shape": { "kind": "rect", "half_width": 8, "half_height": 8 },
            "texture": { "kind": "checker", "period": 2, "a": 0.1, "b": 0.8 },
            "motion": { "center": [start, 12], "velocity": [step, 0] }
        }
    ])
}

/// The score a line of rule 5 ends with.
fn score(ran: &Ran) -> f64 {
    let line = ran.line();
    assert!(line.contains(": similar, "), "{line}");
    let (_, figure) = line.rsplit_once("(score ").unwrap();
    figure.trim_end_matches(')').parse().unwrap()
}

// The square is on screen, at x = 16, in one frame only; elsewhere the frames are flat. Of a
// training sequence only three frames are compared, of a test sequence every one.
#[test]
fn three_training_frames_are_compared_with_every_test_frame() {
    let still_square = still("still", square(0.22, 16, 0));
    for (name, frames, start, step, seen_in_training) in [
        ("frames-middle", 4, -104, 60, true),
        ("frames-unseen", 4, -40, 56, false),
        ("frames-two", 2, -40, 56, true),
        ("frames-five-middle", 5, -104, 60, true),
        ("frames-five-last", 5, -224, 60, true),
    ] {
        let sequence = moving("moving", frames, square(0.2, start, step));
        let still_tested = (
            sequences(vec![training(sequence.clone())]),
            stills(vec![still_square.clone()]),
        );
        let sequence_tested = (
            stills(vec![training(still_square.clone())]),
            sequences(vec![sequence]),
        );
        for (way, (data, test)) in [still_tested, sequence_tested].iter().enumerate() {
            let (data, test) = pair(&format!("{name}-{way}"), data, test);
            if seen_in_training || way == 1 {
                let found = score(&refused(&data, &[&test], 1));
                assert!(found >= 0.8, "{name}: {found}");
            } else {
                let record = record(&exported(&data, &[&test]).0);
                assert_eq!(record["closest"], Value::Null, "{name}");
            }
        }
    }
}

// A picture file has no layers and no seed, so only rule 5 can know it again.
#[test]
fn mirrored_and_turned_copies_are_refused() {
    let dir = folder("mirrored");
    let test = made(
        &dir,
        "test",
        &stills(vec![still("t", only(noise(7, 3.0, 0.1, 0.9)))]),
    );
    let clean = picture(&test.join("stills/t/clean.npy"));
    for (name, swap, flip_x, flip_y) in [
        ("left-right", false, true, false),
        ("upside-down", false, false, true),
        ("half-turn", false, true, true),
        ("swapped", true, false, false),
        ("quarter-turn", true, true, false),
        ("quarter-turn-back", true, false, true),
        ("swapped-half-turn", true, true, true),
    ] {
        let (width, height) = if swap { (24, 32) } else { (32, 24) };
        let turned = Image::from_fn(width, height, 3, Transfer::Linear, |x, y, c| {
            let x = if flip_x { width - 1 - x } else { x };
            let y = if flip_y { height - 1 - y } else { y };
            let (x, y) = if swap { (y, x) } else { (x, y) };
            clean.get(x, y, c)
        });
        let file = format!("{name}.npy");
        std::fs::write(dir.join(&file), Npy::from_image(&turned).encode()).unwrap();
        let item = json!({
            "id": "a",
            "source": { "kind": "npy", "path": file, "transfer": "linear" },
            "ops": []
        });
        let data = dir.join(name);
        build(&parse(&stills(vec![training(item)])), &dir)
            .unwrap()
            .write(&data)
            .unwrap();
        let found = score(&refused(&data, &[&test], 1));
        assert!(found > 0.99, "{name}: {found}");
    }
}

/// The eight clean clips at scale 2 with full scenes, three frames and one sample.
fn clips() -> Vec<Value> {
    let all: Value =
        serde_json::from_str(include_str!("../examples/recipes/upscaler-clips.json")).unwrap();
    let clips: Vec<Value> = all["sequences"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|s| s["id"].as_str().unwrap().ends_with("-x2"))
        .map(|s| {
            let mut s = s.clone();
            s["frames"] = json!(3);
            s["ref_samples"] = json!(1);
            s["in_width"] = json!(20);
            s["in_height"] = json!(12);
            s
        })
        .collect();
    assert_eq!(clips.len(), 8);
    clips
}

/// The clips under other names, another seed and marked for training, after `change`.
fn renamed(change: impl Fn(&mut Value)) -> Value {
    let items = clips()
        .into_iter()
        .map(|mut s| {
            s["id"] = json!(format!("again-{}", s["id"].as_str().unwrap()));
            change(&mut s);
            training(s)
        })
        .collect();
    recipe("0x2", Vec::new(), items)
}

fn add_far_layer(clip: &mut Value) {
    let far = json!({
        "shape": { "kind": "rect", "half_width": 1, "half_height": 1 },
        "texture": flat(0.5),
        "motion": { "center": [-10_000, -10_000] }
    });
    clip["scene"]["layers"].as_array_mut().unwrap().push(far);
}

/// The rule each clip was refused for, by the clip's name.
#[track_caller]
fn rules(data: &Path, test: &Path) -> Vec<(String, String)> {
    let ran = refused(data, &[test], 1);
    let mut found: Vec<(String, String)> = ran
        .out
        .lines()
        .map(|line| {
            let (item, rest) = line.split_once(": ").unwrap();
            let name = item.trim_start_matches("again-").trim_end_matches("-x2");
            (
                name.to_string(),
                rest.split_once(',').unwrap().0.to_string(),
            )
        })
        .collect();
    found.sort();
    found
}

/// The five noise scenes by their seed, and the other three by `rule`.
fn all_eight(rule: &str) -> Vec<(String, String)> {
    let mut expected: Vec<(String, String)> = [
        ("slow-pan", "random"),
        ("fast-pan", "random"),
        ("rotation", "random"),
        ("zoom", "random"),
        ("disocclusion", "random"),
        ("thin-lines", rule),
        ("zone-plate", rule),
        ("shallow-edges", rule),
    ]
    .map(|(name, rule)| (name.to_string(), rule.to_string()))
    .into();
    expected.sort();
    expected
}

// The pass mark: the upscaler clips may not come back under any of these disguises.
#[test]
fn the_upscaler_clips_are_kept_out() {
    let dir = folder("pass-mark");
    let test = made(&dir, "test", &sequences(clips()));

    let a = renamed(|s| s["scene"]["width"] = json!(200));
    let ran = refused(&made(&dir, "a", &a), &[&test], 1);
    assert_eq!(ran.out.lines().count(), 8, "{ran:?}");
    assert!(ran.out.lines().all(|l| l.contains(": scene, ")), "{ran:?}");

    // At the same size the three scenes without noise render the very same files.
    let b = renamed(add_far_layer);
    assert_eq!(rules(&made(&dir, "b", &b), &test), all_eight("picture"));

    // With other samples and input sizes the files differ and rule 5 has to find them. The order is turned
    // round, so that no clip can be judged by the frames of the one in its place.
    let mut b2 = renamed(|s| {
        add_far_layer(s);
        s["ref_samples"] = json!(2);
        s["in_width"] = json!(22);
    });
    b2["sequences"].as_array_mut().unwrap().reverse();
    assert_eq!(rules(&made(&dir, "b2", &b2), &test), all_eight("similar"));

    let mut c = renamed(|s| {
        for layer in s["scene"]["layers"].as_array_mut().unwrap() {
            let x = layer["motion"]["center"][0].as_f64().unwrap_or(0.0);
            let y = layer["motion"]["center"][1].as_f64().unwrap_or(0.0);
            layer["motion"]["center"] = json!([x + 5.0, y]);
            let texture = layer["texture"].as_object_mut().unwrap();
            for name in ["color", "lo", "hi"] {
                let Some(value) = texture.get_mut(name) else {
                    continue;
                };
                let fade = |v: &Value| json!(0.4 * v.as_f64().unwrap() + 0.02);
                *value = match value.as_array() {
                    Some(rgb) => rgb.iter().map(fade).collect(),
                    None => fade(value),
                };
            }
        }
        add_far_layer(s);
    });
    c["sequences"].as_array_mut().unwrap().reverse();
    assert_eq!(rules(&made(&dir, "c", &c), &test), all_eight("similar"));

    let d = renamed(|s| {
        let name = s["id"].as_str().unwrap().to_string();
        let seed = ["slow", "fast", "rotation", "zoom", "disocclusion"]
            .iter()
            .position(|p| name.contains(p));
        let layers = &mut s["scene"]["layers"];
        if let Some(seed) = seed {
            for (i, layer) in layers.as_array_mut().unwrap().iter_mut().enumerate() {
                layer["texture"]["seed"] = json!(9001 + 10 * seed + i);
            }
        } else if name.contains("thin-lines") {
            *layers = only(json!({ "kind": "checker", "period": 12, "a": 0.1, "b": 0.7 }));
        } else if name.contains("shallow-edges") {
            *layers = only(json!({
                "kind": "sine", "period": 17, "angle": 33, "lo": 0.1, "hi": 0.7
            }));
        } else {
            layers[0]["texture"]["k"] = json!(0.02);
            layers[0]["motion"]["center"] = json!([50, 30]);
        }
    });
    let record = record(&exported(&made(&dir, "d", &d), &[&test]).0);
    let closest = record["closest"]["score"].as_f64().unwrap();
    assert!(closest < 0.7, "{record}");
    // A recipe that parses to the same eight clips is what makes D a real run of rule 5.
    assert_eq!(parse(&d).sequences.len(), 8);
}
