//! Keeping test scenes out of training data (SPEC.md section 8.1).

use crate::bail;
use crate::dataset::{require_empty, write_file};
use crate::error::{Error, Result};
use crate::image::Transfer;
use crate::likeness::{likeness, too_alike, Detail};
use crate::manifest::{FileEntry, Manifest, SequenceEntry, StillEntry, MANIFEST_FILE};
use crate::npy::Npy;
use crate::ops::OpRecord;
use crate::recipe::{to_json, ItemId, Purpose, Source};
use crate::scene::{Layer, Texture};
use crate::sha256;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::{Path, PathBuf};

/// The `schema` value of the record of an export.
pub const TRAINING_SCHEMA: &str = "gtbench.training/1";
/// Any change to the rules or their limits raises it.
pub const RULES_VERSION: &str = "gtbench.split/2";
/// The record's name inside an export; a folder without it is not a finished one.
pub const TRAINING_FILE: &str = "training.json";

/// What an export was checked against. It holds no time and no path.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrainingRecord {
    pub schema: String,
    /// Of the bytes of the exported `manifest.json`.
    pub manifest_sha256: String,
    pub rules: String,
    /// One entry for each `TEST`, in the order given.
    pub checked_against: Vec<CheckedAgainst>,
    /// The nearest pair of rule 5; `None` when no two pictures could be compared.
    pub closest: Option<Closest>,
}

/// One dataset of test scenes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CheckedAgainst {
    pub manifest_sha256: String,
    pub test_items: usize,
}

/// The highest score of rule 5 between an exported item and a test item.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Closest {
    pub score: f64,
    pub item: ItemId,
    pub test_item: ItemId,
}

/// Why an item may not be used, in the order the rules are tried.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rule {
    Purpose,
    Scene,
    Random,
    Picture,
    Similar,
}

impl Rule {
    fn name(self) -> &'static str {
        match self {
            Rule::Purpose => "purpose",
            Rule::Scene => "scene",
            Rule::Random => "random",
            Rule::Picture => "picture",
            Rule::Similar => "similar",
        }
    }
}

/// What an item shares with a test item.
#[derive(Clone, Debug, PartialEq)]
pub enum Shared {
    Layers,
    TextureSeed(u64),
    StreamKey(String),
    Picture,
    /// The score of rule 5.
    Detail(f64),
}

/// The test item an item was refused for.
#[derive(Clone, Debug, PartialEq)]
pub struct Against {
    /// The `TEST` folder, as given.
    pub test: PathBuf,
    pub item: ItemId,
    pub shared: Shared,
}

/// One item that may not be used for training.
#[derive(Clone, Debug, PartialEq)]
pub struct Refusal {
    pub item: ItemId,
    pub rule: Rule,
    /// `None` for rule 1, which compares with no test item.
    pub against: Option<Against>,
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}, ", self.item, self.rule.name())?;
        let Some(Against { test, item, shared }) = &self.against else {
            return f.write_str("not marked \"training\"");
        };
        let of = format!("test item \"{item}\" of {}", test.display());
        match shared {
            Shared::Layers => write!(f, "the same layers as {of}"),
            Shared::TextureSeed(seed) => {
                write!(f, "the same random numbers as {of} (texture seed {seed})")
            }
            Shared::StreamKey(key) => {
                write!(f, "the same random numbers as {of} (stream key {key})")
            }
            Shared::Picture => write!(f, "a picture with the same bytes as one of {of}"),
            Shared::Detail(score) => {
                write!(f, "the same detail as {of} (score {score:.3})")
            }
        }
    }
}

/// The outcome of the rules; the export may be written only when `refusals` is empty.
#[derive(Clone, Debug, PartialEq)]
pub struct Checked {
    /// Items of `DATASET`.
    pub items: usize,
    pub test_items: usize,
    /// Items of the `TEST` datasets that are marked for training and were not compared with.
    pub left_out: usize,
    pub refusals: Vec<Refusal>,
    /// Without meaning when an item is refused.
    pub record: TrainingRecord,
    /// The bytes of `DATASET`'s manifest that were checked, and the files it lists.
    manifest: Vec<u8>,
    files: Vec<FileEntry>,
}

/// What the rules need to know about one still or sequence.
struct Item {
    id: ItemId,
    purpose: Purpose,
    /// `None` for a still that was read from a picture file.
    layers: Option<Vec<Layer>>,
    /// Stream keys of its operators.
    keys: BTreeSet<String>,
    /// Hashes of its pictures, damaged ones and views included.
    pictures: BTreeSet<String>,
    /// The clean picture of a still, or every reference frame.
    clean: Vec<FileEntry>,
}

impl Item {
    fn texture_seeds(&self) -> impl Iterator<Item = u64> + '_ {
        self.layers
            .iter()
            .flatten()
            .filter_map(|layer| match layer.texture {
                Texture::ValueNoise { seed, .. } => Some(seed),
                _ => None,
            })
    }
}

/// A dataset whose every file has been checked against its hash.
struct Loaded {
    dir: PathBuf,
    manifest_bytes: Vec<u8>,
    manifest: Manifest,
    items: Vec<Item>,
}

fn keys(steps: &[OpRecord]) -> impl Iterator<Item = String> + '_ {
    steps.iter().flat_map(|s| s.keys.values().cloned())
}

/// The frames of a training sequence that rule 5 compares: first, middle and last.
fn compared_frames(frames: usize) -> Vec<usize> {
    let mut chosen = vec![0, frames / 2, frames.saturating_sub(1)];
    chosen.dedup();
    chosen.retain(|&t| t < frames);
    chosen
}

fn still_item(entry: &StillEntry, mark: Option<Purpose>, layers: Option<Vec<Layer>>) -> Item {
    let pictures = [
        &entry.clean,
        &entry.degraded,
        &entry.views.clean,
        &entry.views.degraded,
    ];
    Item {
        id: entry.id.clone(),
        purpose: Purpose::of(mark),
        layers,
        keys: keys(&entry.steps).collect(),
        pictures: pictures.map(|f| f.sha256.clone()).into(),
        clean: vec![entry.clean.clone()],
    }
}

fn sequence_item(entry: &SequenceEntry, mark: Option<Purpose>, layers: Vec<Layer>) -> Item {
    Item {
        id: entry.id.clone(),
        purpose: Purpose::of(mark),
        layers: Some(layers),
        keys: entry.files.iter().flat_map(|f| keys(&f.steps)).collect(),
        pictures: entry
            .files
            .iter()
            .flat_map(|f| [&f.reference, &f.input, &f.views.reference, &f.views.input])
            .map(|f| f.sha256.clone())
            .collect(),
        clean: entry.files.iter().map(|f| f.reference.clone()).collect(),
    }
}

/// Every manifest entry with its recipe entry, matched by id.
fn items(manifest: &Manifest) -> Result<Vec<Item>> {
    let recipe = &manifest.recipe;
    let mut stills: BTreeMap<_, _> = recipe.stills.iter().map(|s| (&s.id, s)).collect();
    let mut sequences: BTreeMap<_, _> = recipe.sequences.iter().map(|s| (&s.id, s)).collect();
    if stills.len() != recipe.stills.len() || sequences.len() != recipe.sequences.len() {
        bail!("recipe: an id is used twice");
    }
    let mut found = Vec::new();
    for entry in &manifest.stills {
        let Some(spec) = stills.remove(&entry.id) else {
            bail!(
                "stills: \"{}\" has no entry of its own in the recipe",
                entry.id
            );
        };
        let layers = match &spec.source {
            Source::Scene { scene, .. } => Some(scene.layers.clone()),
            Source::Png { .. } | Source::Npy { .. } => None,
        };
        found.push(still_item(entry, spec.purpose, layers));
    }
    for entry in &manifest.sequences {
        let Some(spec) = sequences.remove(&entry.id) else {
            bail!(
                "sequences: \"{}\" has no entry of its own in the recipe",
                entry.id
            );
        };
        found.push(sequence_item(
            entry,
            spec.purpose,
            spec.scene.layers.clone(),
        ));
    }
    let left = stills.keys().chain(sequences.keys()).next();
    if let Some(id) = left {
        bail!("recipe: \"{id}\" has no entry in the manifest");
    }
    Ok(found)
}

fn load(dir: &Path) -> Result<Loaded> {
    let path = dir.join(MANIFEST_FILE);
    let manifest_bytes =
        std::fs::read(&path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
    let manifest = Manifest::read(dir)?;
    for entry in manifest.files() {
        entry
            .read(dir)
            .map_err(|e| Error(format!("{}: {e}", dir.display())))?;
    }
    let items = items(&manifest).map_err(|e| Error(format!("{}: {e}", path.display())))?;
    Ok(Loaded {
        dir: dir.to_path_buf(),
        manifest_bytes,
        manifest,
        items,
    })
}

/// The detail of one stored picture; `None` when it has too little.
fn detail(dir: &Path, entry: &FileEntry) -> Result<Option<Detail>> {
    let fail = |e: Error| Error(format!("{}: {}: {e}", dir.display(), entry.path));
    let bytes = entry
        .read(dir)
        .map_err(|e| Error(format!("{}: {e}", dir.display())))?;
    let Some(transfer) = entry.transfer else {
        return Err(fail(Error::new("a picture needs a transfer")));
    };
    let picture = Npy::decode(&bytes)
        .and_then(|a| a.into_image(transfer))
        .map_err(fail)?;
    if picture.data.is_empty() {
        return Err(fail(Error::new("the picture has no pixels")));
    }
    Ok(Detail::of(&picture))
}

/// The test items of every `TEST`, with the details rule 5 compares against.
struct Tests {
    items: Vec<(PathBuf, Item)>,
    /// Each with the index of its item; a picture that several items hold is here once.
    details: Vec<(usize, Detail)>,
}

impl Tests {
    fn first(&self, shared: impl Fn(&Item) -> Option<Shared>) -> Option<(usize, Shared)> {
        self.items
            .iter()
            .enumerate()
            .find_map(|(i, (_, test))| shared(test).map(|s| (i, s)))
    }
}

/// An item of `DATASET` with its own details, each in every way it can be mirrored and turned.
struct Candidate {
    item: Item,
    details: Vec<Detail>,
}

/// Looks for a test item that a rule finds too close. `closest` collects the scores of rule 5.
type Find = fn(&Candidate, &Tests, &mut Option<Closest>) -> Option<(usize, Shared)>;

/// The rules that compare with test items, in the order they are tried.
const RULES: [(Rule, Find); 4] = [
    (Rule::Scene, same_scene),
    (Rule::Random, same_random_numbers),
    (Rule::Picture, same_picture),
    (Rule::Similar, same_detail),
];

fn same_scene(c: &Candidate, tests: &Tests, _: &mut Option<Closest>) -> Option<(usize, Shared)> {
    let layers = c.item.layers.as_ref()?;
    tests.first(|t| (t.layers.as_ref() == Some(layers)).then_some(Shared::Layers))
}

fn same_random_numbers(
    c: &Candidate,
    tests: &Tests,
    _: &mut Option<Closest>,
) -> Option<(usize, Shared)> {
    tests.first(|t| {
        let seed = c
            .item
            .texture_seeds()
            .find(|seed| t.texture_seeds().any(|other| other == *seed));
        seed.map(Shared::TextureSeed).or_else(|| {
            let key = c.item.keys.intersection(&t.keys).next();
            key.cloned().map(Shared::StreamKey)
        })
    })
}

fn same_picture(c: &Candidate, tests: &Tests, _: &mut Option<Closest>) -> Option<(usize, Shared)> {
    tests.first(|t| (!c.item.pictures.is_disjoint(&t.pictures)).then_some(Shared::Picture))
}

fn same_detail(
    c: &Candidate,
    tests: &Tests,
    closest: &mut Option<Closest>,
) -> Option<(usize, Shared)> {
    let mut best: Option<(usize, f64)> = None;
    for own in &c.details {
        for (i, other) in &tests.details {
            let score = likeness(own, other);
            if best.is_none_or(|(_, high)| score > high) {
                best = Some((*i, score));
            }
        }
    }
    let (i, score) = best?;
    if too_alike(score) {
        return Some((i, Shared::Detail(score)));
    }
    if closest.as_ref().is_none_or(|c| score > c.score) {
        *closest = Some(Closest {
            score,
            item: c.item.id.clone(),
            test_item: tests.items[i].1.id.clone(),
        });
    }
    None
}

/// Decides for every item of `dataset` whether it may be used for training; writes nothing.
pub fn check(dataset: &Path, tests: &[PathBuf]) -> Result<Checked> {
    if tests.is_empty() {
        bail!("no test dataset is named");
    }
    let data = load(dataset)?;
    let mut against = Tests {
        items: Vec::new(),
        details: Vec::new(),
    };
    let mut checked_against = Vec::new();
    let mut left_out = 0;
    let mut seen = BTreeSet::new();
    for dir in tests {
        let test = load(dir)?;
        let before = against.items.len();
        for item in test.items {
            if item.purpose == Purpose::Training {
                left_out += 1;
                continue;
            }
            for entry in &item.clean {
                // The same bytes under another transfer are another picture.
                let srgb = entry.transfer == Some(Transfer::Srgb);
                if seen.insert((entry.sha256.clone(), srgb)) {
                    let index = against.items.len();
                    let found = detail(&test.dir, entry)?;
                    against.details.extend(found.map(|d| (index, d)));
                }
            }
            against.items.push((dir.clone(), item));
        }
        let test_items = against.items.len() - before;
        if test_items == 0 {
            bail!(
                "{}: it has no test item; every item is marked \"training\"",
                dir.display()
            );
        }
        checked_against.push(CheckedAgainst {
            manifest_sha256: sha256::hex(&test.manifest_bytes),
            test_items,
        });
    }

    let items = data.items.len();
    // Rule 1 stands alone: while it fails for any item, no other rule is tried.
    let mut refusals: Vec<Refusal> = data
        .items
        .iter()
        .filter(|item| item.purpose != Purpose::Training)
        .map(|item| Refusal {
            item: item.id.clone(),
            rule: Rule::Purpose,
            against: None,
        })
        .collect();
    let mut closest = None;
    if refusals.is_empty() {
        // One at a time: the details of a large training set would fill the memory.
        for item in data.items {
            let mut details = Vec::new();
            for t in compared_frames(item.clean.len()) {
                if let Some(d) = detail(&data.dir, &item.clean[t])? {
                    details.extend(d.every_way());
                }
            }
            let c = Candidate { item, details };
            let refusal = RULES.iter().find_map(|&(rule, find)| {
                let (i, shared) = find(&c, &against, &mut closest)?;
                let (test, item) = &against.items[i];
                Some(Refusal {
                    item: c.item.id.clone(),
                    rule,
                    against: Some(Against {
                        test: test.clone(),
                        item: item.id.clone(),
                        shared,
                    }),
                })
            });
            refusals.extend(refusal);
        }
    }

    Ok(Checked {
        items,
        test_items: against.items.len(),
        left_out,
        refusals,
        record: TrainingRecord {
            schema: TRAINING_SCHEMA.to_string(),
            manifest_sha256: sha256::hex(&data.manifest_bytes),
            rules: RULES_VERSION.to_string(),
            checked_against,
            closest,
        },
        files: data.manifest.files().into_iter().cloned().collect(),
        manifest: data.manifest_bytes,
    })
}

/// [`check`], and when nothing is refused a copy of `dataset` in `out`, which must be new or empty.
pub fn export(dataset: &Path, tests: &[PathBuf], out: &Path) -> Result<Checked> {
    require_empty(out)?;
    let checked = check(dataset, tests)?;
    if !checked.refusals.is_empty() {
        return Ok(checked);
    }
    for entry in &checked.files {
        write_file(&out.join(&entry.path), &entry.read(dataset)?)?;
    }
    write_file(&out.join(MANIFEST_FILE), &checked.manifest)?;
    // Last, so that a folder with the record is a finished export.
    write_file(
        &out.join(TRAINING_FILE),
        to_json(&checked.record)?.as_bytes(),
    )?;
    Ok(checked)
}

#[cfg(test)]
mod tests {
    use super::compared_frames;

    #[test]
    fn the_first_middle_and_last_frame_are_compared() {
        for (frames, chosen) in [
            (1, vec![0]),
            (2, vec![0, 1]),
            (3, vec![0, 1, 2]),
            (4, vec![0, 2, 3]),
            (5, vec![0, 2, 4]),
            (6, vec![0, 3, 5]),
            (7, vec![0, 3, 6]),
        ] {
            assert_eq!(compared_frames(frames), chosen, "{frames}");
        }
    }
}
