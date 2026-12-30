//! Reading recipes (SPEC.md section 7): what is refused, and that the message names the field.

mod dataset_fixture;

use dataset_fixture::{parse, tiny};
use gtbench::recipe::{Recipe, Seed};
use serde_json::{json, Value};

/// The message for the tiny recipe with the value at `pointer` replaced or added.
fn refusal(pointer: &str, value: Value) -> String {
    let mut recipe = tiny();
    let (parent, name) = pointer.rsplit_once('/').unwrap();
    match recipe.pointer_mut(parent).unwrap() {
        Value::Object(fields) => {
            fields.insert(name.to_string(), value);
        }
        Value::Array(items) => items[name.parse::<usize>().unwrap()] = value,
        other => panic!("{parent} is {other}"),
    }
    Recipe::parse(&recipe.to_string(), "r.json").unwrap_err().0
}

fn assert_names(message: &str, parts: &[&str]) {
    assert!(message.starts_with("r.json: "), "{message}");
    for part in parts {
        assert!(message.contains(part), "{part} is not in: {message}");
    }
}

#[test]
fn unknown_fields_are_refused_at_every_depth() {
    for parent in [
        "",
        "/stills/0",
        "/stills/0/source",
        "/stills/0/ops/0",
        "/sequences/0",
        "/sequences/0/scene",
        "/sequences/0/scene/layers/0",
        "/sequences/0/scene/layers/0/shape",
        "/sequences/0/scene/layers/0/texture",
        "/sequences/0/scene/layers/1/motion",
    ] {
        let message = refusal(&format!("{parent}/colour"), json!(1));
        assert_names(&message, &["unknown field `colour`"]);
    }
}

#[test]
fn ids_outside_the_alphabet_are_refused() {
    let too_long = "a".repeat(65);
    for id in ["", "Disk", "a b", "a/b", "..", "\u{e9}", &too_long] {
        assert_names(&refusal("/stills/0/id", json!(id)), &["stills[0].id"]);
    }
    let mut recipe = tiny();
    recipe["stills"][0]["id"] = json!("a".repeat(64));
    recipe["sequences"][0]["id"] = json!("a-z_09");
    parse(&recipe);
}

#[test]
fn an_id_used_twice_is_refused() {
    let message = refusal("/sequences/0/id", json!("ramp"));
    assert_names(&message, &["sequences[0].id", "\"ramp\"", "twice"]);
}

#[test]
fn seeds_need_0x_and_at_most_16_hex_digits() {
    for seed in [
        json!("5eed"),
        json!("0x"),
        json!("0x10000000000000000"),
        json!("0x00000000000000001"),
        json!("0x+1"),
        json!("0xg"),
        json!(5),
    ] {
        assert_names(&refusal("/seed", seed), &["r.json: seed: "]);
    }
}

#[test]
fn the_largest_seed_round_trips() {
    let mut recipe = tiny();
    recipe["seed"] = json!("0xffffffffffffffff");
    let read = parse(&recipe);
    assert_eq!(read.seed, Seed(u64::MAX));
    let written = serde_json::to_value(&read).unwrap();
    assert_eq!(written["seed"], "0xffffffffffffffff");
}

#[test]
fn a_value_of_the_wrong_type_is_located() {
    let message = refusal("/stills/0/ops/1/p", json!("much"));
    assert_names(&message, &["stills[0].ops[1].p: "]);
    let message = refusal("/sequences/0/scene/layers/1/motion/velocity/0", json!("3"));
    assert_names(
        &message,
        &["sequences[0].scene.layers[1].motion.velocity[0]: "],
    );
    let message = refusal("/stills/0/ops/0/op", json!("gausian_noise"));
    assert_names(&message, &["stills[0].ops[0].op: ", "gausian_noise"]);
}

#[test]
fn values_out_of_range_are_located() {
    for (pointer, value, field) in [
        ("/schema", json!("gtbench.recipe/2"), "schema"),
        (
            "/stills/0/ops/0/sigma",
            json!(-1),
            "stills[0].ops[0]: gaussian_noise: sigma",
        ),
        (
            "/stills/0/source/samples",
            json!(0),
            "stills[0].source.samples",
        ),
        ("/sequences/0/frames", json!(0), "sequences[0].frames"),
        ("/sequences/0/frames", json!(10_001), "sequences[0].frames"),
        (
            "/sequences/0/ref_samples",
            json!(0),
            "sequences[0].ref_samples",
        ),
        ("/sequences/0/in_width", json!(0), "sequences[0].in_width"),
        (
            "/sequences/0/in_width",
            json!(16_385),
            "sequences[0].in_width",
        ),
        (
            "/sequences/0/in_height",
            json!(u64::MAX),
            "sequences[0].in_height",
        ),
        (
            "/sequences/0/ref_samples",
            json!(4097),
            "sequences[0].ref_samples",
        ),
        (
            "/sequences/0/scene/width",
            json!(16_385),
            "sequences[0].scene",
        ),
        (
            "/stills/0/source/scene/height",
            json!(u64::MAX),
            "stills[0].source.scene",
        ),
        ("/sequences/0/scene/layers", json!([]), "sequences[0].scene"),
        (
            "/stills/0/source/scene/layers/0/texture",
            json!({ "kind": "patches", "cols": 65_537, "rows": 65_536, "size": 4, "lo": 0, "hi": 1 }),
            "stills[0].source.scene",
        ),
    ] {
        assert_names(&refusal(pointer, value), &[field]);
    }
}

// The manifest repeats the recipe and must hold no absolute path (SPEC.md section 8).
#[test]
fn an_absolute_picture_path_is_refused() {
    let source = json!({ "kind": "png", "path": "/data/a.png", "transfer": "srgb" });
    let message = refusal("/stills/0/source", source);
    assert_names(&message, &["stills[0].source.path", "/data/a.png"]);
}
