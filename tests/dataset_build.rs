//! Datasets and manifests (SPEC.md sections 7 and 8).

mod dataset_fixture;

use dataset_fixture::{
    disk_layers, folder, frames, parse, picture, plane, sequence, tiny, written,
};
use gtbench::dataset::{build, verify};
use gtbench::image::{Image, Transfer};
use gtbench::manifest::{Manifest, TruthFiles};
use gtbench::npy::{Npy, NpyData};
use gtbench::ops::run_pipeline;
use gtbench::render::{frame_truth, render_point};
use gtbench::{pngio, sha256};
use serde_json::json;
use std::collections::BTreeSet;
use std::path::Path;

/// SHA-256 of the tiny recipe's manifest, which holds the hash of every other
/// file. This is the code's own output. A change of the specification is the
/// only reason to update it.
const TINY_MANIFEST: &str = "1c8cdc6c9bf9c665d993b7d1f1f8f47c5aedb99c0995e9098d4508cda2319169";

fn files_below(dir: &Path, prefix: &str, found: &mut BTreeSet<String>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let entry = entry.unwrap();
        let name = format!("{prefix}{}", entry.file_name().to_str().unwrap());
        if entry.path().is_dir() {
            files_below(&entry.path(), &format!("{name}/"), found);
        } else {
            found.insert(name);
        }
    }
}

#[test]
fn a_dataset_holds_exactly_the_files_of_the_spec() {
    let dir = written("exact-files", &tiny());
    let mut expected: BTreeSet<String> = [
        "manifest.json",
        "stills/ramp/clean.npy",
        "stills/ramp/clean.png",
        "stills/ramp/degraded.npy",
        "stills/ramp/degraded.png",
        "stills/ramp/step1_impulse_mask.npy",
    ]
    .map(String::from)
    .into();
    for t in ["0000", "0001", "0002", "0003"] {
        for name in ["ref", "in"].map(|d| format!("sequences/disk/{d}/{t}")) {
            expected.extend([format!("{name}.npy"), format!("{name}.png")]);
        }
        for map in ["mv", "status", "age", "layer", "edge"] {
            expected.insert(format!("sequences/disk/truth_ref/{map}_{t}.npy"));
        }
        for map in ["mv", "status", "age", "layer"] {
            expected.insert(format!("sequences/disk/truth_in/{map}_{t}.npy"));
        }
    }
    let mut found = BTreeSet::new();
    files_below(&dir, "", &mut found);
    assert_eq!(found, expected);

    expected.remove("manifest.json");
    let manifest = Manifest::read(&dir).unwrap();
    let listed: Vec<String> = manifest.files().iter().map(|f| f.path.clone()).collect();
    assert_eq!(listed.len(), expected.len(), "each file is listed once");
    assert_eq!(BTreeSet::from_iter(listed), expected);
}

#[test]
fn manifest_entries_describe_their_files() {
    let dir = written("entries", &tiny());
    for entry in Manifest::read(&dir).unwrap().files() {
        let path = &entry.path;
        let bytes = std::fs::read(dir.join(path)).unwrap();
        assert_eq!(entry.sha256, sha256::hex(&bytes), "{path}");
        if path.ends_with(".png") {
            let info = png::Decoder::new(std::io::Cursor::new(&bytes))
                .read_info()
                .unwrap();
            let info = info.info();
            assert_eq!(info.bit_depth, png::BitDepth::Sixteen);
            assert_eq!(entry.dtype, ">u2");
            assert_eq!(entry.shape, [info.height as usize, info.width as usize, 3]);
            assert_eq!(entry.transfer, Some(Transfer::Srgb));
            continue;
        }
        let array = Npy::decode(&bytes).unwrap();
        assert_eq!(entry.shape, array.shape, "{path}");
        let is_picture = !path.contains("truth") && !path.contains("step");
        let dtype = match array.data {
            NpyData::F32(_) => "<f4",
            NpyData::U8(_) => "|u1",
            NpyData::U16(_) => "<u2",
        };
        let expected = if is_picture || path.contains("/mv_") {
            "<f4"
        } else {
            "|u1"
        };
        assert_eq!(
            (entry.dtype.as_str(), dtype),
            (expected, expected),
            "{path}"
        );
        let transfer = is_picture.then_some(Transfer::Linear);
        assert_eq!(entry.transfer, transfer, "{path}");
    }
}

// The view of a linear picture is encoded: its PNG value is the sRGB value to 16 bits.
#[test]
fn views_are_srgb_encoded() {
    let dir = written("views", &tiny());
    let linear = picture(&dir.join("sequences/disk/ref/0001.npy"));
    let view = pngio::read(&dir.join("sequences/disk/ref/0001.png"), Transfer::Srgb).unwrap();
    let encoded = linear.to_transfer(Transfer::Srgb);
    // The background is 0.1 to 0.35 in linear light, where encoding adds at least 0.24.
    let mut dark = 0;
    for ((seen, want), raw) in view.data.iter().zip(&encoded.data).zip(&linear.data) {
        assert!((seen - want).abs() < 1e-5);
        if *raw <= 0.35 {
            assert!(seen - raw > 0.2);
            dark += 1;
        }
    }
    assert!(dark > 0);
}

#[test]
fn the_same_recipe_gives_the_same_bytes() {
    let recipe = parse(&tiny());
    let first = build(&recipe, Path::new("")).unwrap();
    let second = build(&recipe, Path::new("elsewhere")).unwrap();
    assert_eq!(first.files, second.files);
    let text = first.manifest.to_text().unwrap();
    assert_eq!(text, second.manifest.to_text().unwrap());
    assert!(text.starts_with("{\n  \"schema\"") && text.ends_with("\n}\n"));
    assert_eq!(sha256::hex(text.as_bytes()), TINY_MANIFEST);
}

#[test]
fn verify_passes_on_a_fresh_dataset_and_names_a_changed_file() {
    let dir = written("verify", &tiny());
    for regenerate in [false, true] {
        let result = verify(&dir, regenerate).unwrap();
        assert_eq!(result.mismatches, Vec::<String>::new());
        assert_eq!(result.files, 5 + 4 * 13);
    }
    let name = "sequences/disk/truth_in/age_0002.npy";
    let mut bytes = std::fs::read(dir.join(name)).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    std::fs::write(dir.join(name), bytes).unwrap();
    std::fs::remove_file(dir.join("stills/ramp/clean.png")).unwrap();
    let mismatches = verify(&dir, false).unwrap().mismatches;
    assert_eq!(mismatches.len(), 2, "{mismatches:?}");
    assert!(mismatches[0].starts_with("stills/ramp/clean.png: "));
    assert!(mismatches[1].starts_with(&format!("{name}: ")));
}

#[test]
fn regenerate_notices_a_changed_recipe() {
    let dir = written("regenerate", &tiny());
    let path = dir.join("manifest.json");
    let mut manifest = Manifest::read(&dir).unwrap();
    manifest.recipe.seed.0 ^= 1;
    std::fs::write(&path, manifest.to_text().unwrap()).unwrap();
    assert!(verify(&dir, false).unwrap().mismatches.is_empty());
    let mismatches = verify(&dir, true).unwrap().mismatches;
    let named = |name: &str| mismatches.iter().any(|m| m.starts_with(name));
    assert!(named("manifest.json: "), "{mismatches:?}");
    assert!(named("stills/ramp/degraded.npy: "));
    // The seed moves only the noise, not the scene.
    assert!(!named("stills/ramp/clean.npy: "));
}

// Halton numbers minus one half. Base 2 of 1, 2, 3, 4: 1/2, 1/4, 3/4, 1/8.
// Base 3 of 1, 2, 3, 4: 1/3, 2/3, 1/9, 4/9.
#[test]
fn jitter_offsets_follow_the_halton_sequence() {
    let dir = written("jitter", &tiny());
    let jitter = &Manifest::read(&dir).unwrap().sequences[0].jitter;
    let expected = [
        [0.0, -1.0 / 6.0],
        [-0.25, 1.0 / 6.0],
        [0.25, -7.0 / 18.0],
        [-0.375, -1.0 / 18.0],
    ];
    assert_eq!(jitter.len(), 4);
    for (got, want) in jitter.iter().zip(expected) {
        assert!((got[0] - want[0]).abs() < 1e-15 && (got[1] - want[1]).abs() < 1e-15);
    }
}

#[test]
fn input_frames_are_jittered_point_samples_with_new_noise() {
    let dir = written("input-frames", &tiny());
    let manifest = Manifest::read(&dir).unwrap();
    let spec = &manifest.recipe.sequences[0];
    let scene = spec.scene.prepare(4).unwrap();
    for (t, stored) in (0..4).zip(frames(&dir, "in")) {
        let offset = manifest.sequences[0].jitter[t as usize];
        let clean = render_point(&scene, t, 16, 12, offset);
        let noisy = run_pipeline(&clean, &spec.input_ops, 0x5eed, "disk", t).unwrap();
        assert_eq!(stored, noisy.image, "frame {t}");
        assert_ne!(stored, clean, "the operators ran");
        assert_eq!(manifest.sequences[0].files[t as usize].steps, noisy.records);
    }
}

#[test]
fn noise_is_new_on_every_frame_of_a_still_scene() {
    let mut recipe = sequence(
        [8, 8],
        2,
        1,
        0,
        plane(json!({ "kind": "flat", "color": 0.5 })),
    );
    recipe["sequences"][0]["input_ops"] = json!([{ "op": "gaussian_noise", "sigma": 0.1 }]);
    let inputs = frames(&written("still-noise", &recipe), "in");
    let same = |a: &Image, b: &Image| a.data.iter().zip(&b.data).filter(|(a, b)| a == b).count();
    assert_eq!(same(&inputs[0], &inputs[1]), 0);
}

#[test]
fn without_jitter_every_offset_is_zero() {
    let recipe = sequence([8, 8], 3, 1, 0, disk_layers([4, 4], 2));
    let entry = &build(&parse(&recipe), Path::new(""))
        .unwrap()
        .manifest
        .sequences[0];
    assert_eq!(entry.jitter, vec![[0.0, 0.0]; 3]);
}

#[test]
fn truth_files_hold_the_scene_truth_on_both_grids() {
    let dir = written("truth", &tiny());
    let manifest = Manifest::read(&dir).unwrap();
    let scene = manifest.recipe.sequences[0].scene.prepare(4).unwrap();
    let read = |path: &str| Npy::read(&dir.join(path)).unwrap();
    let check = |files: &TruthFiles, t: u32, (w, h): (usize, usize)| {
        let truth = frame_truth(&scene, t, w, h);
        assert_eq!(read(&files.mv.path), truth.flow.to_npy());
        assert_eq!(read(&files.status.path), truth.bytes_npy(&truth.status));
        assert_eq!(read(&files.age.path), truth.bytes_npy(&truth.age));
        assert_eq!(read(&files.layer.path), truth.bytes_npy(&truth.layer));
    };
    for (t, files) in (0..4).zip(&manifest.sequences[0].files) {
        check(&files.truth_ref, t, (32, 24));
        check(&files.truth_in, t, (16, 12));
        // The disk's rim mixes two layers, the picture's corners do not.
        let NpyData::U8(edge) = read(&files.truth_ref.edge.as_ref().unwrap().path).data else {
            panic!("byte map expected")
        };
        assert!(edge.contains(&1) && edge[0] == 0 && edge[edge.len() - 1] == 0);
    }
}

// The mask says which input pixels an impulse replaced: everywhere else the
// stored frame is still the clean point sample.
#[test]
fn truth_maps_of_input_operators_are_stored_per_frame() {
    let mut recipe = sequence([16, 12], 3, 1, 0, disk_layers([4, 6], 3));
    recipe["sequences"][0]["input_ops"] =
        json!([{ "op": "impulse_noise", "p": 0.2, "kind": "salt_pepper" }]);
    let dir = written("input-aux", &recipe);
    let manifest = Manifest::read(&dir).unwrap();
    let scene = manifest.recipe.sequences[0].scene.prepare(3).unwrap();
    let mut masks = Vec::new();
    for (t, files) in (0..3).zip(&manifest.sequences[0].files) {
        assert_eq!(files.aux.len(), 1);
        let aux = &files.aux[0];
        assert_eq!((aux.step, aux.name.as_str()), (0, "impulse_mask"));
        let name = format!("sequences/s/aux_in/step0_impulse_mask_000{t}.npy");
        assert_eq!(aux.file.path, name);
        let NpyData::U8(mask) = Npy::read(&dir.join(&name)).unwrap().data else {
            panic!("byte map expected")
        };
        let clean = render_point(&scene, t, 8, 6, [0.0, 0.0]);
        let stored = picture(&dir.join(&files.input.path));
        for y in 0..6 {
            for x in 0..8 {
                let same = (0..3).all(|c| stored.get(x, y, c) == clean.get(x, y, c));
                assert!(mask[y * 8 + x] == 1 || same, "frame {t}, x {x}, y {y}");
            }
        }
        assert!(mask.contains(&1), "frame {t}");
        masks.push(mask);
    }
    assert_ne!(masks[0], masks[1], "the impulses are new on every frame");
    for regenerate in [false, true] {
        let result = verify(&dir, regenerate).unwrap();
        assert_eq!(result.mismatches, Vec::<String>::new());
        assert_eq!(result.files, 3 * 14);
    }
}

// 1e39 is a number in a recipe and infinite as a 32-bit sample.
#[test]
fn a_frame_that_is_not_finite_is_refused() {
    let texture = json!({ "kind": "flat", "color": 1e39 });
    let recipe = sequence([8, 8], 2, 1, 0, plane(texture));
    let message = build(&parse(&recipe), Path::new("")).unwrap_err().0;
    for part in ["sequence \"s\"", "frame 0", "inf"] {
        assert!(message.contains(part), "{part} is not in: {message}");
    }
}

// With a cell this small the lattice index does not fit in 64 bits. It wraps, as the rule for negative indices says.
#[test]
fn a_tiny_noise_cell_still_renders() {
    let texture = json!({ "kind": "value_noise", "cell": 1e-30, "seed": 1, "lo": 0.1, "hi": 0.9 });
    let recipe = sequence([8, 8], 1, 1, 0, plane(texture));
    let dataset = build(&parse(&recipe), Path::new("")).unwrap();
    assert_eq!(dataset.manifest.sequences[0].frames, 1);
}

// The link's target has the right bytes and so the right hash, but the data is not in the dataset.
#[cfg(unix)]
#[test]
fn a_link_out_of_the_dataset_is_a_mismatch() {
    let dir = written("link", &tiny());
    let name = "sequences/disk/in/0001.npy";
    let outside = dir.with_file_name("outside.npy");
    std::fs::rename(dir.join(name), &outside).unwrap();
    std::os::unix::fs::symlink(&outside, dir.join(name)).unwrap();
    let mismatches = verify(&dir, false).unwrap().mismatches;
    assert_eq!(mismatches.len(), 1, "{mismatches:?}");
    assert!(mismatches[0].starts_with(&format!("{name}: ")));
    assert!(mismatches[0].contains("leaves the dataset folder"));
}

#[test]
fn input_operators_must_keep_the_frame_size() {
    let mut recipe = tiny();
    recipe["sequences"][0]["input_ops"] = json!([{
        "op": "resize", "kernel": { "kind": "box" }, "out_width": 8, "out_height": 6
    }]);
    let message = build(&parse(&recipe), Path::new("")).unwrap_err().0;
    assert!(
        message.contains("\"disk\"") && message.contains("8x6"),
        "{message}"
    );
}

#[test]
fn stills_can_start_from_picture_files() {
    let dir = folder("picture-files");
    let img = Image::from_fn(5, 4, 3, Transfer::Srgb, |x, y, c| {
        (x * 40 + y * 20 + c * 7) as f32 / 255.0
    });
    pngio::write(&dir.join("a.png"), &img, 8).unwrap();
    Npy::from_image(&img).write(&dir.join("a.npy")).unwrap();
    let still = |id: &str, kind: &str| {
        json!({
            "id": id,
            "source": { "kind": kind, "path": format!("a.{kind}"), "transfer": "srgb" },
            "ops": [{ "op": "to_linear" }, { "op": "gaussian_noise", "sigma": 0.1 }]
        })
    };
    let recipe = parse(&json!({
        "schema": "gtbench.recipe/1",
        "seed": "0x2",
        "stills": [still("from-png", "png"), still("from-npy", "npy")]
    }));
    let dataset = dir.join("dataset");
    build(&recipe, &dir).unwrap().write(&dataset).unwrap();
    for id in ["from-png", "from-npy"] {
        let clean = picture(&dataset.join(format!("stills/{id}/clean.npy")));
        assert_eq!(clean.data, img.data);
    }
    let still = &Manifest::read(&dataset).unwrap().stills[0];
    assert_eq!(still.clean.transfer, Some(Transfer::Srgb));
    assert_eq!(still.degraded.transfer, Some(Transfer::Linear));

    // The dataset can be made again after the recipe's own files are gone, and says so.
    std::fs::remove_file(dir.join("a.png")).unwrap();
    std::fs::remove_file(dir.join("a.npy")).unwrap();
    let result = verify(&dataset, true).unwrap();
    assert_eq!(result.mismatches, Vec::<String>::new());
    assert_eq!(result.not_remade.len(), 2);
    let message = build(&recipe, &dir).unwrap_err().0;
    assert!(
        message.contains("from-png") && message.contains("a.png"),
        "{message}"
    );
}
