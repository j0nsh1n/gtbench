//! Running a system under test through its job file and scoring what it wrote (SPEC.md section 9).

use crate::bail;
use crate::card::{self, wait_within, Claim, Gate, Reading};
use crate::dataset::{read_picture, require_empty, write_file};
use crate::error::{Error, Result};
use crate::heatmap::colorize;
use crate::image::{Image, Transfer, MAX_SIDE};
use crate::manifest::{FileEntry, Manifest, SequenceEntry};
use crate::npy::{Npy, NpyData};
use crate::pngio;
use crate::recipe::{from_json, read_text, require_schema, to_json, ItemId};
use crate::sha256;
use crate::sut::{run_builtin, Builtin};
use crate::temporal::{evaluate, Sequence, TemporalMaps, TemporalOptions, TemporalReport};
use crate::truth::{Flow, FrameTruth};
use serde::{Deserialize, Serialize};
use std::ffi::OsStr;
use std::fmt;
use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::str::FromStr;
use std::time::{Duration, Instant};

/// The `schema` value of a job file.
pub const JOB_SCHEMA: &str = "gtbench.job/1";
/// The `schema` value of a result file.
pub const RESULT_SCHEMA: &str = "gtbench.result/1";
/// The `schema` value of a run file.
pub const RUN_SCHEMA: &str = "gtbench.run/1";
/// The name of a system's result file inside its output folder.
pub const RESULT_FILE: &str = "result.json";

/// Fewer repeats than this say nothing about the spread of a time.
pub(crate) const MIN_REPEATS_FOR_SPREAD: usize = 3;

/// More repeats than this are a typing mistake, not a measurement.
const MAX_REPEATS: usize = 1000;

/// How long a program that a command started may take to end after it.
const LEFTOVER_WAIT: Duration = Duration::from_secs(1);

/// The longest time limit, one day; a larger number is a typing mistake.
const MAX_TIME_LIMIT: u32 = 86_400;

/// The value shown in the brightest heatmap colour. Fixed, so that the
/// heatmaps of two systems can be compared by eye.
pub const HEATMAP_MAX: f64 = 0.1;

/// Why a command did not succeed; decides the exit code.
#[derive(Clone, Debug, PartialEq)]
pub enum Failure {
    /// A check found something wrong with what it checked.
    Check(Error),
    /// The command could not do its work with what it was given.
    Input(Error),
}

impl From<Error> for Failure {
    fn from(e: Error) -> Self {
        Failure::Input(e)
    }
}

impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (Failure::Check(e) | Failure::Input(e)) = self;
        e.fmt(f)
    }
}

/// One frame of a job.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JobFrame {
    pub index: u32,
    pub input: PathBuf,
    /// Motion vectors on the input grid; `None` for frame 0.
    pub mv: Option<PathBuf>,
    /// `[x, y]` in input pixels.
    pub jitter: [f64; 2],
}

/// The job file: everything a system under test is told.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Job {
    pub schema: String,
    pub sequence: ItemId,
    /// `[width, height]`
    pub in_size: [usize; 2],
    /// `[width, height]`
    pub out_size: [usize; 2],
    /// Of the input frames.
    pub transfer: Transfer,
    pub out_dir: PathBuf,
    pub frames: Vec<JobFrame>,
}

impl Job {
    /// Reads a job file.
    pub fn read(path: &Path) -> Result<Job> {
        let file = path.display().to_string();
        let job: Job = from_json(&read_text(path)?, &file)?;
        require_schema(&job.schema, JOB_SCHEMA).map_err(|e| Error(format!("{file}: {e}")))?;
        let mut sides = job.in_size.iter().chain(&job.out_size);
        if sides.any(|side| !(1..=MAX_SIDE).contains(side)) {
            bail!("{file}: in_size and out_size must be between 1 and {MAX_SIDE} a side");
        }
        Ok(job)
    }
}

fn linear() -> Transfer {
    Transfer::Linear
}

/// The result file a system under test writes beside its frames.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SutResult {
    pub schema: String,
    /// Of the frames it wrote.
    #[serde(default = "linear")]
    pub transfer: Transfer,
    /// Its own time per frame, in milliseconds.
    #[serde(default)]
    pub frame_ms: Option<Vec<f64>>,
    #[serde(default)]
    pub notes: Option<String>,
}

/// The file name of frame `t` in every folder of frames.
pub fn frame_file(t: u32) -> String {
    format!("{t:04}.npy")
}

/// A sequence of a dataset with its reference and truth in memory.
pub struct LoadedSequence {
    pub entry: SequenceEntry,
    /// sRGB-encoded, the form the scores are defined on.
    pub reference: Vec<Image>,
    /// On the reference grid.
    pub truth: Vec<FrameTruth>,
}

impl LoadedSequence {
    /// Reads a sequence and checks every file it uses against its hash.
    pub fn read(dataset: &Path, id: &str) -> Result<LoadedSequence> {
        let entry = Manifest::read(dataset)?
            .sequence(id)
            .map_err(|e| Error(format!("{}: {e}", dataset.display())))?
            .clone();
        for (name, size) in [("ref_size", entry.ref_size), ("in_size", entry.in_size)] {
            if size.iter().any(|side| !(1..=MAX_SIDE).contains(side)) {
                bail!(
                    "{}: sequence \"{id}\": {name} must be between 1 and {MAX_SIDE} a side, got {size:?}",
                    dataset.display()
                );
            }
        }
        let mut reference = Vec::with_capacity(entry.files.len());
        let mut truth = Vec::with_capacity(entry.files.len());
        let array = |file: &FileEntry| -> Result<Npy> {
            Npy::decode(&file.read(dataset)?).map_err(|e| Error(format!("{}: {e}", file.path)))
        };
        let map = |file: &FileEntry| -> Result<Vec<u8>> {
            match array(file)?.data {
                NpyData::U8(values) => Ok(values),
                _ => bail!("{}: a truth map needs |u1 samples", file.path),
            }
        };
        for files in &entry.files {
            let transfer = files.reference.transfer.unwrap_or(Transfer::Linear);
            let frame = array(&files.reference)?.into_image(transfer)?;
            if [frame.width, frame.height] != entry.ref_size {
                bail!(
                    "{}: the frame is {}x{}, the manifest's ref_size says {}x{}",
                    files.reference.path,
                    frame.width,
                    frame.height,
                    entry.ref_size[0],
                    entry.ref_size[1]
                );
            }
            // What the system under test is given must be the dataset's own files as well.
            files.input.read(dataset)?;
            files.truth_in.mv.read(dataset)?;
            reference.push(frame.to_transfer(Transfer::Srgb));
            truth.push(FrameTruth {
                flow: Flow::from_npy(array(&files.truth_ref.mv)?)?,
                status: map(&files.truth_ref.status)?,
                age: map(&files.truth_ref.age)?,
                layer: map(&files.truth_ref.layer)?,
            });
        }
        Ok(LoadedSequence {
            entry,
            reference,
            truth,
        })
    }

    /// Scores display-encoded frames; the maps are the pictures behind the scores.
    pub fn score(
        &self,
        output: &[Image],
        checker: &TemporalOptions,
    ) -> Result<(TemporalReport, TemporalMaps)> {
        let sequence = Sequence {
            output,
            reference: Some(&self.reference),
            truth: &self.truth,
        };
        evaluate(&sequence, checker)
    }

    /// The frames in `dir`, sRGB-encoded; fails on a frame that is missing, misshapen or not finite.
    pub fn read_outputs(&self, dir: &Path, transfer: Transfer) -> Result<Vec<Image>> {
        (0..self.entry.frames)
            .zip(&self.reference)
            .map(|(t, reference)| {
                let path = dir.join(frame_file(t));
                let at = |what: String| Error(format!("frame {t}: {what}"));
                if !path.is_file() {
                    return Err(at(format!("{} is missing", path.display())));
                }
                let frame = read_picture(&path, transfer).map_err(|e| at(e.0))?;
                let size = |i: &Image| (i.height, i.width, i.channels);
                if size(&frame) != size(reference) {
                    return Err(at(format!(
                        "{}: shape is {:?}, expected {:?} (height, width, channels)",
                        path.display(),
                        size(&frame),
                        size(reference)
                    )));
                }
                if let Some(i) = frame.data.iter().position(|v| !v.is_finite()) {
                    let pixel = i / frame.channels;
                    return Err(at(format!(
                        "{}: the sample at x {}, y {} is {}",
                        path.display(),
                        pixel % frame.width,
                        pixel / frame.width,
                        frame.data[i]
                    )));
                }
                Ok(frame.to_transfer(Transfer::Srgb))
            })
            .collect()
    }
}

/// Reads a result file for a sequence of `frames` frames.
pub fn read_result(path: &Path, frames: u32) -> Result<SutResult> {
    let file = path.display().to_string();
    let result: SutResult = from_json(&read_text(path)?, &file)?;
    require_schema(&result.schema, RESULT_SCHEMA).map_err(|e| Error(format!("{file}: {e}")))?;
    if let Some(times) = &result.frame_ms {
        if times.len() != frames as usize {
            bail!(
                "{file}: frame_ms has {} entries for {frames} frames",
                times.len()
            );
        }
    }
    Ok(result)
}

/// The job for one sequence of the dataset in `dataset`, an absolute path like `out_dir`.
pub fn make_job(dataset: &Path, entry: &SequenceEntry, out_dir: &Path) -> Result<Job> {
    let Some(first) = entry.files.first() else {
        bail!("sequence \"{}\" has no frames", entry.id);
    };
    let frames = (0u32..)
        .zip(entry.files.iter().zip(&entry.jitter))
        .map(|(index, (files, &jitter))| JobFrame {
            index,
            input: dataset.join(&files.input.path),
            mv: (index > 0).then(|| dataset.join(&files.truth_in.mv.path)),
            jitter,
        })
        .collect();
    Ok(Job {
        schema: JOB_SCHEMA.to_string(),
        sequence: entry.id.clone(),
        in_size: entry.in_size,
        out_size: entry.ref_size,
        transfer: first.input.transfer.unwrap_or(Transfer::Linear),
        out_dir: out_dir.to_path_buf(),
        frames,
    })
}

/// What `run` tests.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum System {
    /// A built-in system, run inside this process.
    Builtin { name: String },
    /// An outside command and its arguments, without the `--job JOB` that is added.
    Command { argv: Vec<String>, gpu: bool },
}

/// How a number came about.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Label {
    /// Timed here, with its repeat count and spread.
    #[serde(rename = "MEASURED")]
    Measured,
    /// Timed here, too few times to know its spread.
    #[serde(rename = "SINGLE RUN")]
    SingleRun,
    /// Worked out from the frames; the same frames give the same number.
    #[serde(rename = "COMPUTED")]
    Computed,
    /// Taken over from the system under test, not checked here.
    #[serde(rename = "REPORTED")]
    Reported,
}

/// Numbers with the label that applies to all of them.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Labelled<T> {
    pub label: Label,
    pub value: T,
}

/// Smallest, middle and largest of `count` times.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Spread {
    pub count: usize,
    pub min_ms: f64,
    pub median_ms: f64,
    pub max_ms: f64,
}

impl Spread {
    /// Of at least one time.
    pub(crate) fn of(times: &[f64]) -> Spread {
        let mut sorted = times.to_vec();
        sorted.sort_by(f64::total_cmp);
        let n = sorted.len();
        Spread {
            count: n,
            min_ms: sorted[0],
            median_ms: (sorted[(n - 1) / 2] + sorted[n / 2]) / 2.0,
            max_ms: sorted[n - 1],
        }
    }
}

/// Wall time of the whole command.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WallTime {
    pub label: Label,
    /// What the clock ran over.
    pub covers: String,
    pub repeats_ms: Vec<f64>,
    pub spread: Option<Spread>,
}

impl WallTime {
    /// Labels a list of times; only three or more are enough for `MEASURED`.
    pub fn new(repeats_ms: Vec<f64>, covers: &str) -> WallTime {
        let spread = (repeats_ms.len() >= MIN_REPEATS_FOR_SPREAD).then(|| Spread::of(&repeats_ms));
        WallTime {
            label: if spread.is_some() {
                Label::Measured
            } else {
                Label::SingleRun
            },
            covers: covers.to_string(),
            repeats_ms,
            spread,
        }
    }
}

/// The string that stands where no reading was made.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum NotRecorded {
    #[serde(rename = "not recorded")]
    NotRecorded,
}

/// A reading of the card, or `"not recorded"` for a run that does not use one.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Recorded {
    Reading(Box<Reading>),
    Not(NotRecorded),
}

impl From<Option<Reading>> for Recorded {
    fn from(reading: Option<Reading>) -> Self {
        reading.map_or(Recorded::Not(NotRecorded::NotRecorded), |r| {
            Recorded::Reading(Box::new(r))
        })
    }
}

/// State of the graphics card around a run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CardState {
    pub before: Recorded,
    pub after: Recorded,
}

/// The run file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunRecord {
    pub schema: String,
    pub job: Job,
    pub command: System,
    pub wall_time: WallTime,
    /// Whether every repeat wrote the same bytes in every frame file; only with two or more.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub same_frames: Option<bool>,
    pub card_state: CardState,
    pub result: Labelled<SutResult>,
    pub checker: TemporalOptions,
    pub report: Labelled<TemporalReport>,
}

/// The time after which an outside command is stopped: whole seconds, 1 to 86400.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TimeLimit(u32);

impl FromStr for TimeLimit {
    type Err = Error;

    fn from_str(text: &str) -> Result<TimeLimit> {
        match text.parse() {
            Ok(seconds) if (1..=MAX_TIME_LIMIT).contains(&seconds) => Ok(TimeLimit(seconds)),
            _ => bail!(
                "--time-limit must be a whole number of seconds from 1 to {MAX_TIME_LIMIT}, \
                 got \"{text}\""
            ),
        }
    }
}

/// What to run, on what, and where to put the results.
pub struct RunRequest<'a> {
    pub dataset: &'a Path,
    pub sequence: &'a str,
    pub system: System,
    /// A new or empty folder.
    pub out: &'a Path,
    pub repeats: usize,
    pub checker: TemporalOptions,
    /// Whether to write the maps as numbers into `out/maps`.
    pub maps: bool,
    /// Stops an outside command that runs longer.
    pub time_limit: Option<TimeLimit>,
    /// How a card run is started; without effect on any other.
    pub gate: Gate,
    /// The command that reads the card in place of the built-in reader.
    pub card_probe: Option<&'a [String]>,
    /// The claim when the caller holds it already, as for several runs in a row.
    pub claim: Option<&'a Claim>,
}

/// Runs a system on a sequence, scores its frames and writes `run.json` and heatmaps.
pub fn run(request: &RunRequest) -> std::result::Result<RunRecord, Failure> {
    if !(1..=MAX_REPEATS).contains(&request.repeats) {
        let message = format!(
            "--repeats must be between 1 and {MAX_REPEATS}, got {}",
            request.repeats
        );
        return Err(Error(message).into());
    }
    // Before the system runs, not after it.
    request.checker.validate()?;
    let gpu = matches!(request.system, System::Command { gpu: true, .. });
    let lock = match &request.gate {
        Gate::Lock(file) if gpu => Some(file),
        _ => None,
    };
    let pilot = match &request.system {
        System::Builtin { name } => {
            name.parse::<Builtin>()?;
            None
        }
        System::Command { argv, .. } if argv.is_empty() => {
            return Err(Error::new("--sut is empty; it needs the command to run").into());
        }
        System::Command { .. } => {
            let search = std::env::var_os("PATH");
            (gpu && lock.is_none())
                .then(|| find_pilot(search.as_deref()))
                .transpose()?
        }
    };
    let dataset = absolute(request.dataset)?;
    let sequence = LoadedSequence::read(&dataset, request.sequence)?;
    require_empty(request.out)?;
    // The claim and the first reading come before anything is written.
    let mut own = None;
    let claim = match (lock, request.claim) {
        (Some(_), Some(held)) => Some(held),
        (Some(file), None) => Some(&*own.insert(Claim::take(file)?)),
        (None, _) => None,
    };
    let read_card = || gpu.then(|| card::read(request.card_probe)).transpose();
    let before = read_card()?;
    if let (Some(claim), Some(reading)) = (claim, &before) {
        claim.admit(reading)?;
    }
    std::fs::create_dir_all(request.out)
        .map_err(|e| Error(format!("{}: {e}", request.out.display())))?;
    let out = absolute(request.out)?;
    let frames_dir = out.join("out");
    let job = make_job(&dataset, &sequence.entry, &frames_dir)?;
    let job_path = out.join("job.json");
    write_file(&job_path, to_json(&job)?.as_bytes())?;

    let mut times = Vec::new();
    let mut first_frames = None;
    let mut same_frames = (request.repeats > 1).then_some(true);
    let mut last = None;
    let log = out.join("system.log");
    let launch = Launch {
        system: &request.system,
        job: &job,
        job_path: &job_path,
        log: &log,
        pilot: pilot.as_deref(),
        time_limit: request.time_limit,
        claim,
    };
    for _ in 0..request.repeats {
        let started = launch.once(&sequence, same_frames.is_some())?;
        times.push(started.wall_ms);
        if let (Some(same), Some(hashes)) = (&mut same_frames, started.hashes) {
            *same &= *first_frames.get_or_insert_with(|| hashes.clone()) == hashes;
        }
        last = Some((started.result, started.frames));
    }
    let after = read_card()?;
    // Scoring needs no card, so another program may have it from here on.
    drop(own);
    let (result, output) = last.expect("there is at least one repeat");
    let (report, maps) = sequence.score(&output, &request.checker)?;
    write_heatmaps(&maps, &out.join("heatmaps"))?;
    // Before run.json, so that a finished record never stands beside half the maps.
    if request.maps {
        let dir = out.join("maps");
        // The system under test may have written there.
        require_empty(&dir)?;
        write_maps(&maps, &dir)?;
    }
    let covers = if pilot.is_some() {
        "the whole command, with the wait for the card lock"
    } else {
        "the whole command, with reading and writing files"
    };
    let record = RunRecord {
        schema: RUN_SCHEMA.to_string(),
        job,
        command: request.system.clone(),
        wall_time: WallTime::new(times, covers),
        same_frames,
        card_state: CardState {
            before: before.into(),
            after: after.into(),
        },
        result: Labelled {
            label: Label::Reported,
            value: result,
        },
        checker: request.checker.clone(),
        report: Labelled {
            label: Label::Computed,
            value: report,
        },
    };
    write_file(&out.join("run.json"), to_json(&record)?.as_bytes())?;
    Ok(record)
}

/// What it takes to start one system on one job, as often as wanted.
pub(crate) struct Launch<'a> {
    pub system: &'a System,
    /// Its `out_dir` is emptied before every start.
    pub job: &'a Job,
    pub job_path: &'a Path,
    /// Gets everything an outside command prints.
    pub log: &'a Path,
    /// The job gate in front of an outside command.
    pub pilot: Option<&'a Path>,
    pub time_limit: Option<TimeLimit>,
    pub claim: Option<&'a Claim>,
}

/// What one start gave.
pub(crate) struct Started {
    /// From the start until the end of the system.
    pub wall_ms: f64,
    pub result: SutResult,
    /// sRGB-encoded.
    pub frames: Vec<Image>,
    /// Of every frame file, when asked for.
    pub hashes: Option<Vec<String>>,
}

impl Launch<'_> {
    /// Starts the system once, waits for it and reads what it wrote.
    pub(crate) fn once(
        &self,
        sequence: &LoadedSequence,
        hash: bool,
    ) -> std::result::Result<Started, Failure> {
        let frames_dir = &self.job.out_dir;
        // What a system puts in place of the run folder, such as a link, must not be emptied.
        let run_dir = frames_dir.parent().unwrap_or(Path::new(""));
        if absolute(run_dir)? != run_dir {
            let message = format!("{}: the run folder was replaced", run_dir.display());
            return Err(Failure::Check(Error(message)));
        }
        // A frame left over from the last start would hide one that this start did not write.
        if frames_dir.exists() {
            std::fs::remove_dir_all(frames_dir).map_err(Error::from)?;
        }
        std::fs::create_dir_all(frames_dir).map_err(Error::from)?;
        let start = Instant::now();
        match self.system {
            System::Builtin { name } => {
                run_builtin(name, self.job)?;
            }
            System::Command { argv, .. } => {
                let pilot = self.pilot;
                let full = command_line(argv, pilot, self.time_limit, self.job_path);
                let stdin = self.claim.map_or_else(|| Ok(Stdio::null()), Claim::stdin)?;
                run_command(&full, self.log, stdin, self.time_limit, pilot.is_some())?;
            }
        }
        let wall_ms = start.elapsed().as_secs_f64() * 1000.0;
        let result = read_result(&frames_dir.join(RESULT_FILE), sequence.entry.frames)
            .map_err(Failure::Check)?;
        let frames = sequence
            .read_outputs(frames_dir, result.transfer)
            .map_err(Failure::Check)?;
        let hashes = hash
            .then(|| frame_hashes(frames_dir, sequence.entry.frames))
            .transpose()?;
        Ok(Started {
            wall_ms,
            result,
            frames,
            hashes,
        })
    }
}

pub(crate) fn absolute(path: &Path) -> Result<PathBuf> {
    std::fs::canonicalize(path).map_err(|e| Error(format!("{}: {e}", path.display())))
}

/// The hash of every frame file, in order.
fn frame_hashes(dir: &Path, frames: u32) -> Result<Vec<String>> {
    (0..frames)
        .map(|t| {
            let path = dir.join(frame_file(t));
            let bytes =
                std::fs::read(&path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
            Ok(sha256::hex(&bytes))
        })
        .collect()
}

/// The machine's job gate in the folders of `search` (the value of `PATH`). Card runs start only through it.
pub fn find_pilot(search: Option<&OsStr>) -> Result<PathBuf> {
    search
        .into_iter()
        .flat_map(std::env::split_paths)
        // An empty entry would mean the current folder.
        .filter(|dir| !dir.as_os_str().is_empty())
        .map(|dir| dir.join("pilot"))
        .find(|file| file.is_file())
        .ok_or_else(|| {
            Error::new(
                "--gpu: pilot is not on the PATH, and a system that uses the graphics card \
                 is started only through pilot",
            )
        })
}

/// The full command for a job, behind the job gate when `pilot` is given; the gate then keeps `limit`.
pub fn command_line(
    argv: &[String],
    pilot: Option<&Path>,
    limit: Option<TimeLimit>,
    job: &Path,
) -> Vec<String> {
    let mut full = Vec::new();
    if let Some(pilot) = pilot {
        full.push(pilot.display().to_string());
        let gate = "run --gpu --name gtbench.sut";
        full.extend(gate.split(' ').map(String::from));
        if let Some(TimeLimit(seconds)) = limit {
            full.extend(["--time-limit".to_string(), seconds.to_string()]);
        }
        full.push("--".to_string());
    }
    full.extend_from_slice(argv);
    full.extend(["--job".to_string(), job.display().to_string()]);
    full
}

/// The log of a command, opened so that `still_written` can tell whether anybody holds it.
fn open_log(log: &Path) -> std::io::Result<File> {
    let mut options = OpenOptions::new();
    options.create(true).append(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        /// `FILE_SHARE_READ`: others may read along, and a second writer is refused.
        const SHARE_READ: u32 = 1;
        options.share_mode(SHARE_READ);
    }
    let file = options.open(log)?;
    // A disk without locks cannot tell; that is no reason to refuse the run.
    #[cfg(not(windows))]
    if let Err(e @ std::fs::TryLockError::WouldBlock) = file.try_lock() {
        return Err(e.into());
    }
    Ok(file)
}

/// Whether a program that inherited the log of an ended command still has it open after `LEFTOVER_WAIT`.
fn still_written(log: &Path) -> bool {
    let start = Instant::now();
    while open_log(log).is_err() {
        if start.elapsed() >= LEFTOVER_WAIT {
            return true;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    false
}

/// Runs a command to its end, or to `limit`, with everything it prints going to `log`.
/// A `piloted` command starts with pilot, which gets the limit itself, counts it from the start
/// of the system and watches over what the system leaves behind.
fn run_command(
    full: &[String],
    log: &Path,
    stdin: Stdio,
    limit: Option<TimeLimit>,
    piloted: bool,
) -> std::result::Result<(), Failure> {
    let log_file = open_log(log).map_err(|e| Error(format!("{}: {e}", log.display())))?;
    let mut child = Command::new(&full[0])
        .args(&full[1..])
        .stdin(stdin)
        .stdout(log_file.try_clone().map_err(Error::from)?)
        .stderr(log_file)
        .spawn()
        .map_err(|e| Error(format!("the command {:?} did not start: {e}", full[0])))?;
    let status = match limit.filter(|_| !piloted) {
        Some(TimeLimit(seconds)) => {
            wait_within(&mut child, Duration::from_secs(seconds.into())).map_err(Error::from)?
        }
        None => Some(child.wait().map_err(Error::from)?),
    };
    let how = match (status, limit.filter(|_| piloted)) {
        (Some(status), _) if status.success() => {
            if piloted || !still_written(log) {
                return Ok(());
            }
            "ended but left a program running, which would disturb the next run".to_string()
        }
        (Some(status), None) => format!("failed ({status})"),
        (Some(status), Some(TimeLimit(seconds))) => {
            format!("failed ({status}), with --time-limit {seconds} handed to pilot")
        }
        (None, _) => format!(
            "was still running at the time limit of {} s (--time-limit) and was stopped",
            limit.map_or(0, |l| l.0)
        ),
    };
    Err(Failure::Check(Error(format!(
        "the command {:?} {how}; what it printed is in {}",
        full.join(" "),
        log.display()
    ))))
}

/// Writes `error_NNNN.png`, `residual_NNNN.png` and, when the sequence is as long as the window, `shimmer.png`.
pub fn write_heatmaps(maps: &TemporalMaps, dir: &Path) -> Result<()> {
    let write = |name: String, map: &Image| {
        write_file(
            &dir.join(name),
            &pngio::encode(&colorize(map, HEATMAP_MAX), 8)?,
        )
    };
    for (kind, frames) in [("error", &maps.error), ("residual", &maps.residual)] {
        for (t, map) in frames.iter().enumerate() {
            write(format!("{kind}_{t:04}.png"), map)?;
        }
    }
    if let Some(shimmer) = &maps.shimmer {
        write("shimmer.png".to_string(), &shimmer.map)?;
    }
    Ok(())
}

/// Writes the maps behind the figures as `.npy`, with the masks of the pixels they count (SPEC.md section 9.3).
pub fn write_maps(maps: &TemporalMaps, dir: &Path) -> Result<()> {
    // The maps have one channel, and their files have no axis for it.
    let write = |name: String, grid: &Image, data: NpyData| {
        let shape = vec![grid.height, grid.width];
        write_file(&dir.join(name), &Npy { shape, data }.encode())
    };
    for (kind, frames) in [("error", &maps.error), ("residual", &maps.residual)] {
        for (t, map) in frames.iter().enumerate() {
            let name = format!("{kind}_{t:04}.npy");
            write(name, map, NpyData::F32(map.data.clone()))?;
        }
    }
    for (t, (valid, grid)) in maps.valid.iter().zip(&maps.error).enumerate() {
        let name = format!("valid_{t:04}.npy");
        write(name, grid, NpyData::U8(valid.clone()))?;
    }
    if let Some(shimmer) = &maps.shimmer {
        let grid = &shimmer.map;
        let values = NpyData::F32(grid.data.clone());
        write("shimmer.npy".to_string(), grid, values)?;
        let mask = NpyData::U8(shimmer.valid.clone());
        write("shimmer_valid.npy".to_string(), grid, mask)?;
    }
    Ok(())
}
