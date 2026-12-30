//! The text and video clips: what the recipe promises, and the stored scores that belong to it.

use gtbench::compare::{compare, Allowances};
use gtbench::ops::{Op, Subsampling};
use gtbench::recipe::{to_json, Recipe, SequenceSpec};
use gtbench::scene::Shape;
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
    Recipe::read(&in_crate("examples/recipes/text-video-clips.json")).unwrap()
}

fn has_text(clip: &SequenceSpec) -> bool {
    let text = |shape: &Shape| matches!(shape, Shape::Text { .. });
    clip.scene.layers.iter().any(|l| text(&l.shape))
}

// Ten clips of letters and seven of one scene with coloured letters.
#[test]
fn ten_clips_of_text_and_seven_of_coloured_text() {
    let recipe = recipe();
    assert!(recipe.stills.is_empty());
    let clips = recipe.sequences;
    assert_eq!(clips.len(), 17);
    for clip in &clips {
        assert!(has_text(clip), "{}", clip.id);
        assert_eq!((clip.scene.width, clip.scene.height), (240, 144));
        assert_eq!(clip.frames, 32);
    }
    let named: Vec<&str> = clips.iter().map(|c| c.id.as_str()).collect();
    assert_eq!(
        named[..10],
        [
            "text-still-x15",
            "text-still-x2",
            "text-still-x3",
            "text-pan-x2",
            "text-pan-x3",
            "text-scroll-x2",
            "text-turn-x2",
            "text-over-motion-x2",
            "text-uncovered-x2",
            "text-faint-x2",
        ]
    );
    let sizes: Vec<(usize, usize)> = clips[..3]
        .iter()
        .map(|c| (c.in_width, c.in_height))
        .collect();
    assert_eq!(sizes, [(160, 96), (120, 72), (80, 48)]);
    assert!(clips[..10].iter().all(|c| c.input_ops.is_empty()));
}

// The same scene every time, so a difference between two of the seven comes from the storage.
#[test]
fn the_coloured_scene_once_clean_and_six_times_through_video() {
    let clips = recipe().sequences;
    let colour = &clips[10..];
    assert_eq!(colour[0].id.as_str(), "colour-clean-x2");
    assert!(colour[0].input_ops.is_empty());
    let mut stored = BTreeSet::new();
    for clip in colour {
        assert!(clip.id.as_str().starts_with("colour-"), "{}", clip.id);
        assert_eq!(clip.scene, colour[0].scene, "{}", clip.id);
        assert_eq!((clip.in_width, clip.in_height), (120, 72));
    }
    for clip in &colour[1..] {
        // The noisy clip has its noise in linear light, before the picture is encoded.
        let [.., Op::ToSrgb, video @ Op::Video { chroma, .. }, Op::ToLinear] = &clip.input_ops[..]
        else {
            panic!("{}: does not end in to_srgb, video, to_linear", clip.id)
        };
        assert!(
            stored.insert(format!("{video:?} {}", clip.input_ops.len())),
            "{}: twice",
            clip.id
        );
        assert_eq!(
            *chroma == Subsampling::Cs444,
            clip.id.as_str().contains("-444-"),
            "{}",
            clip.id
        );
    }
    assert_eq!(stored.len(), 6);
}

// The stored scores belong to the clips of this recipe and no other. After a change to it,
// make the clips and the six score files again, then update the README's hash and this one.
#[test]
fn the_recipe_is_the_one_the_scores_were_made_from() {
    assert_eq!(
        sha256::hex(to_json(&recipe()).unwrap().as_bytes()),
        "bb38c1efc3bffc549bf0ee2660a5cb67fea964193c008383fef64f60a9a87df5"
    );
}

#[test]
fn every_baseline_covers_every_clip() {
    let ids: BTreeSet<String> = recipe()
        .sequences
        .iter()
        .map(|c| c.id.to_string())
        .collect();
    let readme = std::fs::read_to_string(in_crate("README.md")).unwrap();
    for system in SYSTEMS {
        let path = in_crate("examples/baselines/text-video-clips").join(format!("{system}.json"));
        let text = std::fs::read_to_string(&path).unwrap();
        let scores = Scores::read(&path).unwrap();
        assert_eq!(
            text,
            to_json(&scores).unwrap(),
            "{system}: not in the form the tool writes"
        );
        let scored: BTreeSet<String> = scores.sequences.keys().map(|id| id.to_string()).collect();
        assert_eq!(scored, ids, "{system}");
        assert!(readme.contains(&scores.manifest_sha256), "{system}");
        let same = compare(&scores, &scores, &Allowances::default()).unwrap();
        assert!(same.judged > 0 && same.worse.is_empty(), "{system}");
    }
}
