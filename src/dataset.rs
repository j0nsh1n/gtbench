//! Making a dataset from a recipe, writing it and checking it (SPEC.md sections 7 and 8).

use crate::bail;
use crate::error::{Error, Result};
use crate::image::{Image, Transfer};
use crate::manifest::{
    AuxEntry, FileEntry, FrameFiles, FrameViews, Manifest, SequenceEntry, StillEntry, StillViews,
    Tool, TruthFiles, MANIFEST_FILE, MANIFEST_SCHEMA, SPEC_VERSION,
};
use crate::npy::{Npy, NpyData};
use crate::ops::{run_pipeline, AuxArray};
use crate::pngio;
use crate::recipe::{ItemId, Recipe, Seed, SequenceSpec, Source, StillSpec};
use crate::render::{frame_truth, jitter_offset, render_point, render_reference};
use crate::sha256;
use crate::truth::FrameTruth;
use std::collections::BTreeMap;
use std::path::Path;

/// PNG stores 16-bit samples with the high byte first.
const VIEW_DTYPE: &str = ">u2";

/// One file before it is written.
#[derive(Clone, Debug, PartialEq)]
pub struct BuiltFile {
    /// Relative to the dataset folder, with `/` separators.
    pub path: String,
    pub bytes: Vec<u8>,
}

/// A whole dataset in memory.
#[derive(Clone, Debug, PartialEq)]
pub struct Dataset {
    pub manifest: Manifest,
    /// Every file but the manifest.
    pub files: Vec<BuiltFile>,
}

/// Where the clean pictures of `png` and `npy` stills are read from.
#[derive(Clone, Copy)]
enum Pictures<'a> {
    /// The files the recipe names, relative to this folder.
    BesideRecipe(&'a Path),
    /// The clean pictures stored in this dataset: the recipe's own files are not part of a dataset.
    InDataset(&'a Path),
}

/// Makes everything a recipe describes; `base_dir` is the folder of the recipe file.
pub fn build(recipe: &Recipe, base_dir: &Path) -> Result<Dataset> {
    build_from(recipe, Pictures::BesideRecipe(base_dir))
}

fn build_from(recipe: &Recipe, pictures: Pictures) -> Result<Dataset> {
    recipe.validate()?;
    let mut files = Files(Vec::new());
    let mut stills = Vec::with_capacity(recipe.stills.len());
    for still in &recipe.stills {
        let entry = build_still(still, recipe.seed, pictures, &mut files)
            .map_err(|e| Error(format!("still \"{}\": {e}", still.id)))?;
        stills.push(entry);
    }
    let mut sequences = Vec::with_capacity(recipe.sequences.len());
    for sequence in &recipe.sequences {
        let entry = build_sequence(sequence, recipe.seed, &mut files)
            .map_err(|e| Error(format!("sequence \"{}\": {e}", sequence.id)))?;
        sequences.push(entry);
    }
    Ok(Dataset {
        manifest: Manifest {
            schema: MANIFEST_SCHEMA.to_string(),
            spec: SPEC_VERSION.to_string(),
            tool: Tool {
                name: env!("CARGO_PKG_NAME").to_string(),
                version: env!("CARGO_PKG_VERSION").to_string(),
            },
            seed: recipe.seed,
            recipe: recipe.clone(),
            stills,
            sequences,
        },
        files: files.0,
    })
}

/// Collects files and describes each one for the manifest.
struct Files(Vec<BuiltFile>);

impl Files {
    fn add(
        &mut self,
        path: String,
        bytes: Vec<u8>,
        dtype: &str,
        shape: Vec<usize>,
        transfer: Option<Transfer>,
    ) -> FileEntry {
        let entry = FileEntry {
            path: path.clone(),
            sha256: sha256::hex(&bytes),
            dtype: dtype.to_string(),
            shape,
            transfer,
        };
        self.0.push(BuiltFile { path, bytes });
        entry
    }

    fn array(&mut self, path: String, array: &Npy, transfer: Option<Transfer>) -> FileEntry {
        let dtype = match array.data {
            NpyData::F32(_) => "<f4",
            NpyData::U8(_) => "|u1",
            NpyData::U16(_) => "<u2",
        };
        self.add(path, array.encode(), dtype, array.shape.clone(), transfer)
    }

    fn picture(&mut self, path: String, img: &Image) -> FileEntry {
        self.array(path, &Npy::from_image(img), Some(img.transfer))
    }

    /// A 16-bit PNG for looking at, always sRGB-encoded.
    fn view(&mut self, path: String, img: &Image) -> Result<FileEntry> {
        let bytes = pngio::encode(&img.to_transfer(Transfer::Srgb), 16)?;
        let shape = vec![img.height, img.width, img.channels];
        Ok(self.add(path, bytes, VIEW_DTYPE, shape, Some(Transfer::Srgb)))
    }

    /// The truth maps of a pipeline; `path` names the file for a step and a map.
    fn aux(&mut self, aux: &[AuxArray], path: impl Fn(u32, &str) -> String) -> Vec<AuxEntry> {
        aux.iter()
            .map(|a| AuxEntry {
                step: a.op_index,
                name: a.name.clone(),
                file: self.array(path(a.op_index, &a.name), &a.array, None),
            })
            .collect()
    }

    fn truth(&mut self, dir: &str, t: u32, truth: &FrameTruth, edge: Option<&[u8]>) -> TruthFiles {
        let mut map =
            |name: &str, array: Npy| self.array(format!("{dir}/{name}_{t:04}.npy"), &array, None);
        TruthFiles {
            mv: map("mv", truth.flow.to_npy()),
            status: map("status", truth.bytes_npy(&truth.status)),
            age: map("age", truth.bytes_npy(&truth.age)),
            layer: map("layer", truth.bytes_npy(&truth.layer)),
            edge: edge.map(|e| map("edge", truth.bytes_npy(e))),
        }
    }
}

fn clean_path(id: &ItemId) -> String {
    format!("stills/{id}/clean.npy")
}

fn build_still(
    still: &StillSpec,
    seed: Seed,
    pictures: Pictures,
    files: &mut Files,
) -> Result<StillEntry> {
    let clean = clean_picture(still, pictures)?;
    let out = run_pipeline(&clean, &still.ops, seed.0, still.id.as_str(), 0)?;
    let dir = format!("stills/{}", still.id);
    Ok(StillEntry {
        id: still.id.clone(),
        clean: files.picture(clean_path(&still.id), &clean),
        degraded: files.picture(format!("{dir}/degraded.npy"), &out.image),
        views: StillViews {
            clean: files.view(format!("{dir}/clean.png"), &clean)?,
            degraded: files.view(format!("{dir}/degraded.png"), &out.image)?,
        },
        steps: out.records,
        aux: files.aux(&out.aux, |k, name| format!("{dir}/step{k}_{name}.npy")),
    })
}

fn clean_picture(still: &StillSpec, pictures: Pictures) -> Result<Image> {
    let picture = match (&still.source, pictures) {
        (
            Source::Scene {
                scene,
                frame,
                samples,
            },
            _,
        ) => {
            let prepared = scene.prepare(frame + 1)?;
            render_reference(&prepared, *frame, scene.width, scene.height, *samples).image
        }
        (Source::Png { transfer, .. } | Source::Npy { transfer, .. }, Pictures::InDataset(dir)) => {
            read_picture(&dir.join(clean_path(&still.id)), *transfer)?
        }
        (Source::Png { path, transfer }, Pictures::BesideRecipe(base)) => {
            pngio::read(&base.join(path), *transfer)?
        }
        (Source::Npy { path, transfer }, Pictures::BesideRecipe(base)) => {
            read_picture(&base.join(path), *transfer)?
        }
    };
    if picture.data.is_empty() {
        bail!("the source picture has no pixels");
    }
    if let Some(v) = picture.data.iter().find(|v| !v.is_finite()) {
        bail!("the source picture holds a {v}");
    }
    Ok(picture)
}

/// A `.npy` picture; a two-dimensional array is refused because the recipe rules ask for a channel axis.
pub(crate) fn read_picture(path: &Path, transfer: Transfer) -> Result<Image> {
    let array = Npy::read(path)?;
    if array.shape.len() != 3 {
        bail!(
            "{}: a picture needs shape (height, width, channels), the array has {:?}",
            path.display(),
            array.shape
        );
    }
    array
        .into_image(transfer)
        .map_err(|e| Error(format!("{}: {e}", path.display())))
}

fn build_sequence(spec: &SequenceSpec, seed: Seed, files: &mut Files) -> Result<SequenceEntry> {
    let (width, height) = (spec.scene.width, spec.scene.height);
    let (in_width, in_height) = (spec.in_width, spec.in_height);
    let scene = spec.scene.prepare(spec.frames)?;
    let dir = format!("sequences/{}", spec.id);
    let mut entry = SequenceEntry {
        id: spec.id.clone(),
        frames: spec.frames,
        ref_size: [width, height],
        in_size: [in_width, in_height],
        jitter: Vec::new(),
        files: Vec::new(),
    };
    for t in 0..spec.frames {
        let offset = match spec.jitter_period {
            0 => [0.0, 0.0],
            period => jitter_offset(t, period),
        };
        let reference = render_reference(&scene, t, width, height, spec.ref_samples);
        let sampled = render_point(&scene, t, in_width, in_height, offset);
        let input = run_pipeline(&sampled, &spec.input_ops, seed.0, spec.id.as_str(), t)
            .map_err(|e| Error(format!("input_ops: {e}")))?;
        for (what, frame) in [("reference", &reference.image), ("input", &input.image)] {
            if let Some(v) = frame.data.iter().find(|v| !v.is_finite()) {
                bail!("{what} frame {t} holds a {v}; the scene's colours or texture settings are out of range");
            }
        }
        if (input.image.width, input.image.height) != (in_width, in_height) {
            bail!(
                "input_ops turn the {in_width}x{in_height} input into {}x{}; they must keep its size, \
                 because the motion vectors belong to it",
                input.image.width,
                input.image.height
            );
        }
        let truth_ref = frame_truth(&scene, t, width, height);
        let truth_in = frame_truth(&scene, t, in_width, in_height);
        entry.jitter.push(offset);
        entry.files.push(FrameFiles {
            reference: files.picture(format!("{dir}/ref/{t:04}.npy"), &reference.image),
            input: files.picture(format!("{dir}/in/{t:04}.npy"), &input.image),
            views: FrameViews {
                reference: files.view(format!("{dir}/ref/{t:04}.png"), &reference.image)?,
                input: files.view(format!("{dir}/in/{t:04}.png"), &input.image)?,
            },
            truth_ref: files.truth(
                &format!("{dir}/truth_ref"),
                t,
                &truth_ref,
                Some(&reference.edge),
            ),
            truth_in: files.truth(&format!("{dir}/truth_in"), t, &truth_in, None),
            steps: input.records,
            aux: files.aux(&input.aux, |k, name| {
                format!("{dir}/aux_in/step{k}_{name}_{t:04}.npy")
            }),
        });
    }
    Ok(entry)
}

/// Refuses an empty folder name.
pub fn require_name(dir: &Path) -> Result<()> {
    // An unset variable in a script gives an empty name, and files under it land in the current folder.
    if dir.as_os_str().is_empty() {
        bail!("the name of the output folder is empty");
    }
    Ok(())
}

/// Fails when `dir` exists and holds anything, so that no run mixes with an older one.
pub fn require_empty(dir: &Path) -> Result<()> {
    require_name(dir)?;
    match std::fs::read_dir(dir) {
        Ok(mut entries) => {
            if entries.next().is_some() {
                bail!(
                    "{}: this folder is not empty; name a new one",
                    dir.display()
                );
            }
            Ok(())
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => bail!("{}: {e}", dir.display()),
    }
}

/// Writes a file and the folders above it; a failure names the file.
pub(crate) fn write_file(path: &Path, bytes: &[u8]) -> Result<()> {
    let write = || -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, bytes)
    };
    write().map_err(|e| Error(format!("{}: {e}", path.display())))
}

impl Dataset {
    /// Writes the dataset into `dir`, which must be new or empty.
    pub fn write(&self, dir: &Path) -> Result<()> {
        require_empty(dir)?;
        for file in &self.files {
            write_file(&dir.join(&file.path), &file.bytes)?;
        }
        // Last, so that a folder with a manifest is a complete dataset.
        write_file(
            &dir.join(MANIFEST_FILE),
            self.manifest.to_text()?.as_bytes(),
        )
    }
}

/// The result of checking a dataset.
#[derive(Clone, Debug, PartialEq)]
pub struct Verification {
    /// Files the manifest lists.
    pub files: usize,
    /// One line per file that is not what it should be; empty when all is well.
    pub mismatches: Vec<String>,
    /// Stills whose clean picture came from a file outside the dataset; empty without `regenerate`.
    pub not_remade: Vec<ItemId>,
}

/// Recomputes every hash; with `regenerate` also runs the stored recipe again and compares the result.
pub fn verify(dir: &Path, regenerate: bool) -> Result<Verification> {
    let manifest = Manifest::read(dir)?;
    let mut result = Verification {
        files: manifest.files().len(),
        mismatches: Vec::new(),
        not_remade: Vec::new(),
    };
    for entry in manifest.files() {
        if let Err(e) = entry.read(dir) {
            result.mismatches.push(e.0);
        }
    }
    if !regenerate {
        return Ok(result);
    }
    let from_file = |s: &&StillSpec| !matches!(s.source, Source::Scene { .. });
    result.not_remade = manifest
        .recipe
        .stills
        .iter()
        .filter(from_file)
        .map(|s| s.id.clone())
        .collect();
    match build_from(&manifest.recipe, Pictures::InDataset(dir)) {
        Ok(fresh) => compare(&manifest, &fresh.manifest, dir, &mut result.mismatches)?,
        Err(e) => result.mismatches.push(format!(
            "{MANIFEST_FILE}: the stored recipe does not run: {e}"
        )),
    }
    Ok(result)
}

fn compare(
    stored: &Manifest,
    fresh: &Manifest,
    dir: &Path,
    mismatches: &mut Vec<String>,
) -> Result<()> {
    let hashes = |m: &Manifest| -> BTreeMap<String, String> {
        m.files()
            .into_iter()
            .map(|f| (f.path.clone(), f.sha256.clone()))
            .collect()
    };
    let (listed, made) = (hashes(stored), hashes(fresh));
    for (path, hash) in &made {
        match listed.get(path) {
            Some(listed) if listed == hash => {}
            Some(listed) => mismatches.push(format!(
                "{path}: the stored recipe makes a file with sha256 {hash}, the manifest says {listed}"
            )),
            None => mismatches.push(format!(
                "{path}: the stored recipe makes this file, the manifest does not list it"
            )),
        }
    }
    for path in listed.keys().filter(|p| !made.contains_key(*p)) {
        mismatches.push(format!(
            "{path}: the manifest lists this file, the stored recipe does not make it"
        ));
    }
    let on_disk = std::fs::read(dir.join(MANIFEST_FILE))?;
    if on_disk != fresh.to_text()?.as_bytes() {
        mismatches.push(format!(
            "{MANIFEST_FILE}: differs from the manifest its own recipe makes"
        ));
    }
    Ok(())
}
