//! One system on every sequence of a dataset, and the score file that results (SPEC.md section 9.1).

use crate::bail;
use crate::card::{Claim, Gate};
use crate::dataset::{require_empty, write_file};
use crate::error::{Error, Result};
use crate::harness::{run, Failure, RunRequest, System, TimeLimit};
use crate::manifest::{Manifest, MANIFEST_FILE};
use crate::recipe::{from_json, read_text, require_schema, to_json, ItemId};
use crate::sha256;
use crate::temporal::{TemporalOptions, TemporalReport, SCORING_VERSION};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

/// The `schema` value of a score file.
pub const SCORES_SCHEMA: &str = "gtbench.scores/1";
/// The score file's name inside the folder of a suite run.
pub const SCORES_FILE: &str = "scores.json";

/// The report of every sequence of one dataset. It holds no time and no path,
/// so the same frames give the same bytes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scores {
    pub schema: String,
    /// Of the bytes of the dataset's `manifest.json`.
    pub manifest_sha256: String,
    pub spec: String,
    /// The rules that made the reports, [`SCORING_VERSION`] of the tool that wrote the file.
    pub scoring: String,
    pub system: System,
    pub checker: TemporalOptions,
    pub sequences: BTreeMap<ItemId, TemporalReport>,
}

impl Scores {
    /// Reads a score file.
    pub fn read(path: &Path) -> Result<Scores> {
        let file = path.display().to_string();
        let scores: Scores = from_json(&read_text(path)?, &file)?;
        require_schema(&scores.schema, SCORES_SCHEMA).map_err(|e| Error(format!("{file}: {e}")))?;
        if scores.sequences.is_empty() {
            bail!("{file}: sequences is empty, so there is nothing to compare");
        }
        Ok(scores)
    }
}

/// What to run, on what, and where to put the results.
pub struct SuiteRequest<'a> {
    pub dataset: &'a Path,
    pub system: System,
    /// A new or empty folder.
    pub out: &'a Path,
    pub checker: TemporalOptions,
    /// Whether each run writes its maps as numbers.
    pub maps: bool,
    /// Stops an outside command that runs longer on one sequence.
    pub time_limit: Option<TimeLimit>,
    /// How card runs are started; a claim is held over all sequences.
    pub gate: Gate,
    /// The command that reads the card in place of the built-in reader.
    pub card_probe: Option<&'a [String]>,
}

/// Runs the system once on each sequence, in the order of the manifest, into
/// `out/<id>`, and writes `out/scores.json` when every sequence passed.
pub fn run_suite(request: &SuiteRequest) -> std::result::Result<Scores, Failure> {
    // The hash is of the bytes read now, before any run could change the file.
    let manifest_path = request.dataset.join(MANIFEST_FILE);
    let manifest_bytes = std::fs::read(&manifest_path)
        .map_err(|e| Error(format!("{}: {e}", manifest_path.display())))?;
    let manifest = Manifest::read(request.dataset)?;
    if manifest.sequences.is_empty() {
        return Err(Error(format!(
            "{}: the dataset has no sequences to run",
            manifest_path.display()
        ))
        .into());
    }
    require_empty(request.out)?;
    let claim = match (&request.system, &request.gate) {
        (System::Command { gpu: true, .. }, Gate::Lock(file)) => Some(Claim::take(file)?),
        _ => None,
    };

    let mut sequences = BTreeMap::new();
    for entry in &manifest.sequences {
        let out = request.out.join(entry.id.as_str());
        let record = run(&RunRequest {
            dataset: request.dataset,
            sequence: entry.id.as_str(),
            system: request.system.clone(),
            out: &out,
            repeats: 1,
            checker: request.checker.clone(),
            maps: request.maps,
            time_limit: request.time_limit,
            gate: request.gate.clone(),
            card_probe: request.card_probe,
            claim: claim.as_ref(),
        })
        .map_err(|failure| in_sequence(failure, &entry.id))?;
        // An id used twice would already have stopped at the folder of the second run.
        sequences.insert(entry.id.clone(), record.report.value);
    }
    let scores = Scores {
        schema: SCORES_SCHEMA.to_string(),
        manifest_sha256: sha256::hex(&manifest_bytes),
        spec: manifest.spec,
        scoring: SCORING_VERSION.to_string(),
        system: request.system.clone(),
        checker: request.checker.clone(),
        sequences,
    };
    write_file(&request.out.join(SCORES_FILE), to_json(&scores)?.as_bytes())?;
    Ok(scores)
}

/// The same failure, with the sequence named in front of its message.
fn in_sequence(failure: Failure, id: &ItemId) -> Failure {
    let name = |e: Error| Error(format!("sequence \"{id}\": {e}"));
    match failure {
        Failure::Check(e) => Failure::Check(name(e)),
        Failure::Input(e) => Failure::Input(name(e)),
    }
}
