//! The upscaler clips: what the recipe promises, and the stored scores that belong to it.

use gtbench::compare::{compare, Allowances};
use gtbench::recipe::{to_json, Recipe, SequenceSpec};
use gtbench::sha256;
use gtbench::suite::Scores;
use std::collections::BTreeSet;
use std::path::PathBuf;

const SYSTEMS: [&str; 6] = [
    "accumulate-0.9",
    "accumulate-0.9-clamp",
    "bicubic",
    "bilinear",
    "lanczos3",
    "nearest",
];

fn in_crate(path: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(path)
}

fn recipe() -> Recipe {
    Recipe::read(&in_crate("examples/recipes/upscaler-clips.json")).unwrap()
}

fn clips() -> Vec<SequenceSpec> {
    let recipe = recipe();
    assert!(recipe.stills.is_empty());
    recipe.sequences
}

fn baseline(system: &str) -> (String, Scores) {
    let path = in_crate("examples/baselines/upscaler-clips").join(format!("{system}.json"));
    (
        std::fs::read_to_string(&path).unwrap(),
        Scores::read(&path).unwrap(),
    )
}

// 240 x 144 divided by 1.5, 2 and 3; every size once clean and once noisy.
#[test]
fn eight_scenes_at_three_sizes_clean_and_noisy() {
    let clips = clips();
    assert_eq!(clips.len(), 48);
    let mut scenes = BTreeSet::new();
    for six in clips.chunks(6) {
        let scene = six[0].id.as_str().strip_suffix("-x15").unwrap();
        scenes.insert(scene);
        let wanted = [("x15", 160, 96), ("x2", 120, 72), ("x3", 80, 48)];
        for (pair, (size, width, height)) in six.chunks(2).zip(wanted) {
            let [clean, noisy] = pair else {
                panic!("a clip without its twin")
            };
            assert_eq!(clean.id.as_str(), format!("{scene}-{size}"));
            assert_eq!(noisy.id.as_str(), format!("{scene}-{size}-noisy"));
            assert!(clean.input_ops.is_empty() && !noisy.input_ops.is_empty());
            for clip in pair {
                assert_eq!(clip.scene, six[0].scene, "{}", clip.id);
                assert_eq!((clip.scene.width, clip.scene.height), (240, 144));
                assert_eq!((clip.in_width, clip.in_height), (width, height));
                assert_eq!(clip.frames, 32);
            }
        }
    }
    assert_eq!(scenes.len(), 8);
}

// The stored scores belong to the clips of this recipe and no other. After a change to it,
// make the clips and the six score files again, then update the README's hash and this one.
#[test]
fn the_recipe_is_the_one_the_scores_were_made_from() {
    assert_eq!(
        sha256::hex(to_json(&recipe()).unwrap().as_bytes()),
        "0b98092ddd7101bd1c24e2bcba20810bfd899e159eeda433e6f81b54707c80b1"
    );
}

// Judged: six figures on all 48 clips, four ages on the 18 clips of the three scenes that
// uncover something.
#[test]
fn every_baseline_covers_every_clip() {
    let ids: BTreeSet<String> = clips().iter().map(|c| c.id.to_string()).collect();
    let readme = std::fs::read_to_string(in_crate("README.md")).unwrap();
    for system in SYSTEMS {
        let (text, scores) = baseline(system);
        assert_eq!(
            text,
            to_json(&scores).unwrap(),
            "{system}: not in the form the tool writes"
        );
        let scored: BTreeSet<String> = scores.sequences.keys().map(|id| id.to_string()).collect();
        assert_eq!(scored, ids, "{system}");
        assert!(readme.contains(&scores.manifest_sha256), "{system}");
        let same = compare(&scores, &scores, &Allowances::default()).unwrap();
        assert_eq!((same.judged, same.worse.len()), (6 * 48 + 4 * 18, 0));
    }
}

// The purpose of the clips: an upscaler that keeps old frames without checking them is
// caught where the disk uncovers its background, at every size.
#[test]
fn the_unclamped_accumulator_fails_where_the_background_is_uncovered() {
    let (_, unclamped) = baseline("accumulate-0.9");
    let (_, clamped) = baseline("accumulate-0.9-clamp");
    let found = compare(&unclamped, &clamped, &Allowances::default()).unwrap();
    for clip in clips()
        .iter()
        .filter(|c| c.id.as_str().starts_with("disocclusion"))
    {
        for age in 0..4 {
            let figure = format!("age_curve[{age}]");
            assert!(
                found
                    .worse
                    .iter()
                    .any(|w| w.sequence == clip.id && w.figure == figure),
                "{}: {figure} is not worse",
                clip.id
            );
        }
    }
}
