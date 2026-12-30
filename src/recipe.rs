//! Recipes: what a dataset is made from (SPEC.md section 7), and the strict
//! JSON reading that every file of the suite goes through.

use crate::bail;
use crate::error::{Error, Result};
use crate::image::{Transfer, MAX_SIDE};
use crate::ops::Op;
use crate::scene::Scene;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeSet;
use std::fmt;
use std::path::{Component, Path};

/// The `schema` value of a recipe.
pub const RECIPE_SCHEMA: &str = "gtbench.recipe/1";

/// File names hold the frame number in four digits.
const MAX_FRAMES: u32 = 10_000;

/// More samples per pixel than this only cost time: 64 x 64 positions in every pixel.
const MAX_SAMPLES: usize = 4096;

/// The seed of a dataset. In JSON it is a hex string, because a JSON number cannot hold every 64-bit value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct Seed(pub u64);

impl TryFrom<String> for Seed {
    type Error = Error;

    fn try_from(text: String) -> Result<Seed> {
        let digits = text.strip_prefix("0x").unwrap_or("");
        // from_str_radix alone would also take a sign.
        let well_formed =
            (1..=16).contains(&digits.len()) && digits.bytes().all(|b| b.is_ascii_hexdigit());
        match u64::from_str_radix(digits, 16) {
            Ok(seed) if well_formed => Ok(Seed(seed)),
            _ => bail!("a seed is \"0x\" and 1 to 16 hex digits, got {text:?}"),
        }
    }
}

impl From<Seed> for String {
    fn from(seed: Seed) -> String {
        format!("{:#x}", seed.0)
    }
}

/// The name of a still or a sequence: 1 to 64 characters from `a-z`, `0-9`, `-` and `_`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct ItemId(String);

impl ItemId {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for ItemId {
    type Error = Error;

    fn try_from(text: String) -> Result<ItemId> {
        let legal = |b: u8| matches!(b, b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_');
        if !(1..=64).contains(&text.len()) || !text.bytes().all(legal) {
            bail!("an id is 1 to 64 characters from a-z, 0-9, - and _, got {text:?}");
        }
        Ok(ItemId(text))
    }
}

impl From<ItemId> for String {
    fn from(id: ItemId) -> String {
        id.0
    }
}

impl fmt::Display for ItemId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Where the clean picture of a still comes from.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Source {
    /// The reference render of one frame of a scene, in linear light.
    Scene {
        scene: Scene,
        frame: u32,
        samples: usize,
    },
    /// A PNG file; `path` is relative to the recipe file.
    Png { path: String, transfer: Transfer },
    /// A `<f4` array of shape (height, width, channels); `path` is relative to the recipe file.
    Npy { path: String, transfer: Transfer },
}

/// What an item is for. It changes no sample; `export-training` reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Purpose {
    Training,
    Test,
}

impl Purpose {
    /// An item without a mark is a test item, so that nothing is trained on by being forgotten.
    pub fn of(mark: Option<Purpose>) -> Purpose {
        mark.unwrap_or(Purpose::Test)
    }
}

/// One picture and the operators that damage it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StillSpec {
    pub id: ItemId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub purpose: Option<Purpose>,
    pub source: Source,
    pub ops: Vec<Op>,
}

/// One frame sequence: reference frames and the smaller, jittered input frames.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SequenceSpec {
    pub id: ItemId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub purpose: Option<Purpose>,
    pub scene: Scene,
    pub frames: u32,
    pub ref_samples: usize,
    pub in_width: usize,
    pub in_height: usize,
    /// Frames until the jitter offsets repeat; 0 for no jitter.
    pub jitter_period: u32,
    pub input_ops: Vec<Op>,
}

/// A recipe file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Recipe {
    pub schema: String,
    pub seed: Seed,
    #[serde(default)]
    pub stills: Vec<StillSpec>,
    #[serde(default)]
    pub sequences: Vec<SequenceSpec>,
}

impl Recipe {
    /// Reads and checks a recipe file.
    pub fn read(path: &Path) -> Result<Recipe> {
        Recipe::parse(&read_text(path)?, &path.display().to_string())
    }

    /// Reads and checks a recipe; `file` is its name in error messages.
    pub fn parse(text: &str, file: &str) -> Result<Recipe> {
        let recipe: Recipe = from_json(text, file)?;
        recipe
            .validate()
            .map_err(|e| Error(format!("{file}: {e}")))?;
        Ok(recipe)
    }

    /// Fails, naming the field, on everything the types cannot rule out.
    pub fn validate(&self) -> Result<()> {
        require_schema(&self.schema, RECIPE_SCHEMA)?;
        if self.stills.is_empty() && self.sequences.is_empty() {
            bail!("stills and sequences are both empty, so there is nothing to make");
        }
        let mut seen = BTreeSet::new();
        for (i, still) in self.stills.iter().enumerate() {
            let at = format!("stills[{i}]");
            unique(&mut seen, &still.id, &at)?;
            still.source.validate(&format!("{at}.source"))?;
            validate_ops(&still.ops, &format!("{at}.ops"))?;
        }
        for (i, sequence) in self.sequences.iter().enumerate() {
            let at = format!("sequences[{i}]");
            unique(&mut seen, &sequence.id, &at)?;
            sequence.validate(&at)?;
        }
        Ok(())
    }
}

impl Source {
    fn validate(&self, at: &str) -> Result<()> {
        match self {
            Source::Scene {
                scene,
                frame,
                samples,
            } => {
                in_range(*samples, MAX_SAMPLES, &format!("{at}.samples"))?;
                if *frame >= MAX_FRAMES {
                    bail!("{at}.frame must be at most {}, got {frame}", MAX_FRAMES - 1);
                }
                check_scene(scene, frame + 1, at)
            }
            Source::Png { path, .. } | Source::Npy { path, .. } => {
                // An absolute path would end up in the manifest, which must not depend on the machine.
                let absolute = Path::new(path)
                    .components()
                    .any(|c| matches!(c, Component::RootDir | Component::Prefix(_)));
                if absolute || path.is_empty() {
                    bail!("{at}.path must be relative to the recipe file, got {path:?}");
                }
                Ok(())
            }
        }
    }
}

impl SequenceSpec {
    fn validate(&self, at: &str) -> Result<()> {
        if !(1..=MAX_FRAMES).contains(&self.frames) {
            bail!(
                "{at}.frames must be between 1 and {MAX_FRAMES}, got {}",
                self.frames
            );
        }
        in_range(self.ref_samples, MAX_SAMPLES, &format!("{at}.ref_samples"))?;
        in_range(self.in_width, MAX_SIDE, &format!("{at}.in_width"))?;
        in_range(self.in_height, MAX_SIDE, &format!("{at}.in_height"))?;
        check_scene(&self.scene, self.frames, at)?;
        validate_ops(&self.input_ops, &format!("{at}.input_ops"))
    }
}

fn check_scene(scene: &Scene, frames: u32, at: &str) -> Result<()> {
    scene
        .prepare(frames)
        .map_err(|e| Error(format!("{at}.scene: {e}")))?;
    Ok(())
}

fn unique<'a>(seen: &mut BTreeSet<&'a ItemId>, id: &'a ItemId, at: &str) -> Result<()> {
    if !seen.insert(id) {
        bail!("{at}.id: \"{id}\" is used twice; every still and sequence needs its own id");
    }
    Ok(())
}

fn in_range(value: usize, most: usize, field: &str) -> Result<()> {
    if !(1..=most).contains(&value) {
        bail!("{field} must be between 1 and {most}, got {value}");
    }
    Ok(())
}

fn validate_ops(ops: &[Op], at: &str) -> Result<()> {
    for (i, op) in ops.iter().enumerate() {
        op.validate()
            .map_err(|e| Error(format!("{at}[{i}]: {e}")))?;
    }
    Ok(())
}

/// Fails unless a file says it follows the rules this code was written for.
pub(crate) fn require_schema(found: &str, expected: &str) -> Result<()> {
    if found != expected {
        bail!("schema must be {expected:?}, got {found:?}");
    }
    Ok(())
}

pub(crate) fn read_text(path: &Path) -> Result<String> {
    std::fs::read_to_string(path).map_err(|e| Error(format!("{}: {e}", path.display())))
}

/// Two-space indented JSON with one final newline, the form of every JSON file the suite writes.
pub fn to_json<T: Serialize>(value: &T) -> Result<String> {
    let mut text = serde_json::to_string_pretty(value)?;
    text.push('\n');
    Ok(text)
}

/// Reads JSON into a strict type; a failure names `file` and the field.
pub(crate) fn from_json<T: DeserializeOwned>(text: &str, file: &str) -> Result<T> {
    serde_json::from_str(text).map_err(|e| {
        let message = e.to_string();
        let names_its_field = ["missing field", "unknown field", "duplicate field"]
            .iter()
            .any(|start| message.starts_with(start));
        match serde_json::from_str::<Value>(text) {
            Ok(value) if !names_its_field => match blame::<T>(value) {
                Some(field) => Error(format!("{file}: {field}: {message}")),
                None => Error(format!("{file}: {message}")),
            },
            _ => Error(format!("{file}: {message}")),
        }
    })
}

/// The path of the value that `T` refuses, such as `stills[0].ops[1].sigma`.
/// serde's own message gives only a line, and for the tagged types not even
/// the right one. The culprit is the value without which the complaint changes.
fn blame<T: DeserializeOwned>(mut root: Value) -> Option<String> {
    let refusal = |v: &Value| {
        serde_json::from_value::<T>(v.clone())
            .err()
            .map(|e| e.to_string())
    };
    let complaint = refusal(&root)?;
    let (mut pointer, mut path) = (String::new(), String::new());
    loop {
        match root.pointer(&pointer)?.clone() {
            Value::Object(fields) => {
                let mut culprits = Vec::new();
                for name in fields.keys() {
                    let mut without = fields.clone();
                    without.remove(name);
                    *root.pointer_mut(&pointer)? = Value::Object(without);
                    if refusal(&root).as_ref() != Some(&complaint) {
                        culprits.push(name.clone());
                    }
                }
                *root.pointer_mut(&pointer)? = Value::Object(fields);
                // Without its tag a value fails in another way whatever was wrong with it.
                let is_tag = |name: &String| name == "op" || name == "kind";
                let culprit = culprits.iter().find(|n| !is_tag(n)).or(culprits.first());
                let Some(name) = culprit else { break };
                if !path.is_empty() {
                    path.push('.');
                }
                path.push_str(name);
                pointer.push('/');
                pointer.push_str(&name.replace('~', "~0").replace('/', "~1"));
            }
            Value::Array(items) => {
                // Items are read in order, so the shortest prefix with the same complaint ends in the culprit.
                let (mut good, mut bad) = (0, items.len());
                while good < bad {
                    let middle = (good + bad) / 2;
                    *root.pointer_mut(&pointer)? = Value::Array(items[..middle].to_vec());
                    if refusal(&root).as_ref() == Some(&complaint) {
                        bad = middle;
                    } else {
                        good = middle + 1;
                    }
                }
                *root.pointer_mut(&pointer)? = Value::Array(items);
                let Some(i) = bad.checked_sub(1) else { break };
                path.push_str(&format!("[{i}]"));
                pointer.push_str(&format!("/{i}"));
            }
            _ => break,
        }
    }
    (!path.is_empty()).then_some(path)
}
