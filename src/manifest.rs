//! The manifest: what a dataset holds and how each file was made (SPEC.md section 8).

use crate::bail;
use crate::error::{Error, Result};
use crate::image::Transfer;
use crate::ops::OpRecord;
use crate::recipe::{from_json, read_text, require_schema, to_json, ItemId, Recipe, Seed};
use crate::sha256;
use serde::{Deserialize, Serialize};
use std::path::{Component, Path};

/// The `schema` value of a manifest.
pub const MANIFEST_SCHEMA: &str = "gtbench.manifest/1";

/// The version of the rules that decide every generated sample.
pub const SPEC_VERSION: &str = "gtbench.spec/1";

/// The manifest's name inside a dataset folder.
pub const MANIFEST_FILE: &str = "manifest.json";

/// One file of a dataset.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FileEntry {
    /// Relative to the manifest, with `/` separators.
    pub path: String,
    pub sha256: String,
    /// The sample type in numpy's notation.
    pub dtype: String,
    pub shape: Vec<usize>,
    /// Only for pictures.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transfer: Option<Transfer>,
}

impl FileEntry {
    /// The file's bytes; fails when they are not the ones the manifest describes.
    pub fn read(&self, dataset: &Path) -> Result<Vec<u8>> {
        let inside = Path::new(&self.path)
            .components()
            .all(|c| matches!(c, Component::Normal(_)));
        if !inside {
            bail!("{}: this path leaves the dataset folder", self.path);
        }
        let file = dataset.join(&self.path);
        // The text of a path cannot show a link that leads out of the folder.
        let real = |path: &Path| {
            std::fs::canonicalize(path).map_err(|e| Error(format!("{}: {e}", self.path)))
        };
        if !real(&file)?.starts_with(real(dataset)?) {
            bail!("{}: this path leaves the dataset folder", self.path);
        }
        let bytes = std::fs::read(&file).map_err(|e| Error(format!("{}: {e}", self.path)))?;
        let found = sha256::hex(&bytes);
        if found != self.sha256 {
            bail!(
                "{}: sha256 is {found}, the manifest says {}",
                self.path,
                self.sha256
            );
        }
        Ok(bytes)
    }
}

/// The program that made a dataset.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tool {
    pub name: String,
    pub version: String,
}

/// The PNG views of a still.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StillViews {
    pub clean: FileEntry,
    pub degraded: FileEntry,
}

/// A truth map that one step left behind.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AuxEntry {
    pub step: u32,
    pub name: String,
    pub file: FileEntry,
}

/// One still of a dataset.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StillEntry {
    pub id: ItemId,
    pub clean: FileEntry,
    pub degraded: FileEntry,
    pub views: StillViews,
    pub steps: Vec<OpRecord>,
    pub aux: Vec<AuxEntry>,
}

/// The PNG views of one frame.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrameViews {
    #[serde(rename = "ref")]
    pub reference: FileEntry,
    pub input: FileEntry,
}

/// The truth maps of one frame on one grid.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TruthFiles {
    pub mv: FileEntry,
    pub status: FileEntry,
    pub age: FileEntry,
    pub layer: FileEntry,
    /// Only on the reference grid.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edge: Option<FileEntry>,
}

/// Everything that belongs to one frame.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrameFiles {
    #[serde(rename = "ref")]
    pub reference: FileEntry,
    pub input: FileEntry,
    pub views: FrameViews,
    pub truth_ref: TruthFiles,
    pub truth_in: TruthFiles,
    /// How the input frame was damaged.
    pub steps: Vec<OpRecord>,
    /// The truth maps of those steps.
    pub aux: Vec<AuxEntry>,
}

/// One sequence of a dataset.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SequenceEntry {
    pub id: ItemId,
    /// The number of frames.
    pub frames: u32,
    /// `[width, height]` of the reference frames.
    pub ref_size: [usize; 2],
    /// `[width, height]` of the input frames.
    pub in_size: [usize; 2],
    /// The sample offset `[x, y]` of every input frame, in input pixels.
    pub jitter: Vec<[f64; 2]>,
    /// One entry per frame.
    pub files: Vec<FrameFiles>,
}

/// The manifest file. The order of the fields is the order of the keys.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub schema: String,
    pub spec: String,
    pub tool: Tool,
    pub seed: Seed,
    pub recipe: Recipe,
    pub stills: Vec<StillEntry>,
    pub sequences: Vec<SequenceEntry>,
}

impl Manifest {
    /// Reads the manifest of the dataset in `dir`.
    pub fn read(dir: &Path) -> Result<Manifest> {
        let path = dir.join(MANIFEST_FILE);
        let file = path.display().to_string();
        let manifest: Manifest = from_json(&read_text(&path)?, &file)?;
        require_schema(&manifest.schema, MANIFEST_SCHEMA)
            .map_err(|e| Error(format!("{file}: {e}")))?;
        for sequence in &manifest.sequences {
            let frames = sequence.frames as usize;
            if sequence.files.len() != frames || sequence.jitter.len() != frames {
                bail!(
                    "{file}: sequence \"{}\": frames says {frames}, but files has {} entries and jitter {}",
                    sequence.id,
                    sequence.files.len(),
                    sequence.jitter.len()
                );
            }
        }
        Ok(manifest)
    }

    /// The text of the manifest file.
    pub fn to_text(&self) -> Result<String> {
        to_json(self)
    }

    /// Every file the manifest lists.
    pub fn files(&self) -> Vec<&FileEntry> {
        let mut all = Vec::new();
        for s in &self.stills {
            all.extend([&s.clean, &s.degraded, &s.views.clean, &s.views.degraded]);
            all.extend(s.aux.iter().map(|a| &a.file));
        }
        for f in self.sequences.iter().flat_map(|s| &s.files) {
            all.extend([&f.reference, &f.input, &f.views.reference, &f.views.input]);
            for t in [&f.truth_ref, &f.truth_in] {
                all.extend([&t.mv, &t.status, &t.age, &t.layer]);
                all.extend(&t.edge);
            }
            all.extend(f.aux.iter().map(|a| &a.file));
        }
        all
    }

    /// The sequence called `id`; a failure lists the ones there are.
    pub fn sequence(&self, id: &str) -> Result<&SequenceEntry> {
        if let Some(found) = self.sequences.iter().find(|s| s.id.as_str() == id) {
            return Ok(found);
        }
        let known: Vec<&str> = self.sequences.iter().map(|s| s.id.as_str()).collect();
        bail!(
            "the dataset has no sequence \"{id}\" (it has: {})",
            if known.is_empty() {
                "none".to_string()
            } else {
                known.join(", ")
            }
        )
    }
}
