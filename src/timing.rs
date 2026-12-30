//! Which of two systems is faster on one sequence, or that this is not decided (SPEC.md section 9.5).

use crate::card::{self, Claim, Gate, Maybe, Reading, LOAD_LIMIT};
use crate::dataset::{require_empty, write_file};
use crate::error::{Error, Result};
use crate::harness::{
    absolute, make_job, Failure, Job, Label, Launch, LoadedSequence, Spread, System, TimeLimit,
    MIN_REPEATS_FOR_SPREAD, RESULT_FILE,
};
use crate::recipe::{to_json, ItemId};
use crate::sut::Builtin;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::path::{Path, PathBuf};

/// The `schema` value of a timing file.
pub const TIMING_SCHEMA: &str = "gtbench.timing/1";
/// The timing file's name inside the folder of a comparison.
pub const TIMING_FILE: &str = "timing.json";
/// The rounds of a comparison that names none.
pub const DEFAULT_ROUNDS: usize = 6;

/// More rounds than this are a typing mistake, not a measurement.
const MAX_ROUNDS: usize = 1000;

/// With fewer rounds, two equal systems would get a name by luck too often.
const ROUNDS_TO_DECIDE: usize = 6;

/// A difference smaller than this share of the times is rounding, not speed.
const ROUNDING: f64 = 1e-9;

/// The longest frame time a system may report, in ms; larger ones would overflow a sum.
const MAX_FRAME_MS: f64 = 1e9;

/// The counted runs of a round. A drift that grows evenly adds the same to both systems. Every
/// second round is turned round, so that an uneven one, such as a card that gets faster after a
/// rest, helps a in one round and b in the next and cannot name either.
fn order(round: u32) -> [Side; 4] {
    if round % 2 == 1 {
        [Side::A, Side::B, Side::B, Side::A]
    } else {
        [Side::B, Side::A, Side::A, Side::B]
    }
}

/// One of the two systems.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Side {
    A,
    B,
}

impl fmt::Display for Side {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Side::A => "a",
            Side::B => "b",
        })
    }
}

/// A run of a round.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TimedRun {
    /// From 1.
    pub round: u32,
    pub system: Side,
    /// Timed here, from the start of the system to its end.
    pub wall_ms: f64,
    /// The median of the times the system reports, without the warm-up frames.
    pub frame_ms: Option<f64>,
}

/// Whether the frames of the runs were the same bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Repeats {
    /// All runs of a, the uncounted ones included.
    pub a_repeatable: bool,
    pub b_repeatable: bool,
    /// The first runs of both.
    pub a_equals_b: bool,
}

/// Per round the mean of b minus the mean of a; above 0, a is faster.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Difference {
    pub per_round: Vec<f64>,
    pub min: f64,
    pub median: f64,
    pub max: f64,
}

/// What one kind of time says about the two systems.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Comparison {
    pub label: Label,
    /// Over all counted runs of a.
    pub a: Spread,
    pub b: Spread,
    pub difference_ms: Difference,
    /// `None` when this is not decided.
    pub faster: Option<Side>,
}

/// Who kept other programs off the card.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ClaimKind {
    CardLock,
    None,
}

/// The timing file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TimingRecord {
    pub schema: String,
    pub sequence: ItemId,
    pub a: System,
    pub b: System,
    /// The first frames whose reported times are left out.
    pub warm_up: u32,
    pub claim: ClaimKind,
    /// The first two runs of every round: the card has rested during the reading before them.
    pub uncounted: Vec<TimedRun>,
    pub runs: Vec<TimedRun>,
    pub frames: Repeats,
    pub wall: Comparison,
    pub frame: Option<Comparison>,
    pub readings: Vec<Reading>,
    /// The rounds beside a reading that shows another program or another setting.
    pub disturbed: Vec<u32>,
}

/// The median of the reported times without the first `warm_up`, which must be fewer than all.
pub fn median_after(times: &[f64], warm_up: u32) -> f64 {
    Spread::of(&times[warm_up as usize..]).median_ms
}

/// Why no system is called faster; empty when one is.
pub fn undecided(per_round: &[f64], frames: &Repeats, disturbed: &[u32]) -> Vec<String> {
    let mut why = Vec::new();
    if per_round.len() < ROUNDS_TO_DECIDE {
        why.push(format!(
            "too few rounds ({}, {ROUNDS_TO_DECIDE} are needed)",
            per_round.len()
        ));
    }
    if !(per_round.iter().all(|&d| d > 0.0) || per_round.iter().all(|&d| d < 0.0)) {
        why.push("the rounds disagree".to_string());
    }
    for (side, repeatable) in [
        (Side::A, frames.a_repeatable),
        (Side::B, frames.b_repeatable),
    ] {
        if !repeatable {
            why.push(format!("system {side} is not repeatable"));
        }
    }
    if !disturbed.is_empty() {
        let rounds: Vec<String> = disturbed.iter().map(u32::to_string).collect();
        why.push(format!("disturbed in round {}", rounds.join(", ")));
    }
    why
}

/// The results over `wall_ms` and over `frame_ms`; the second only when every run has one.
/// `runs` holds both systems in every round from 1 on.
pub fn results(
    runs: &[TimedRun],
    frames: &Repeats,
    disturbed: &[u32],
) -> (Comparison, Option<Comparison>) {
    let rounds = runs.iter().map(|r| r.round).max().unwrap_or(0);
    let judge = |times: Vec<f64>, label: Label| {
        let of = |side: Side, round: Option<u32>| -> Vec<f64> {
            runs.iter()
                .zip(&times)
                .filter(|(r, _)| r.system == side && round.is_none_or(|n| r.round == n))
                .map(|(_, &t)| t)
                .collect()
        };
        let mean = |t: Vec<f64>| t.iter().sum::<f64>() / t.len() as f64;
        let per_round: Vec<f64> = (1..=rounds)
            .map(|n| {
                let (a, b) = (mean(of(Side::A, Some(n))), mean(of(Side::B, Some(n))));
                if (b - a).abs() <= ROUNDING * a.max(b) {
                    0.0
                } else {
                    b - a
                }
            })
            .collect();
        let spread = Spread::of(&per_round);
        let faster = undecided(&per_round, frames, disturbed)
            .is_empty()
            .then(|| {
                if spread.min_ms > 0.0 {
                    Side::A
                } else {
                    Side::B
                }
            });
        Comparison {
            label,
            a: Spread::of(&of(Side::A, None)),
            b: Spread::of(&of(Side::B, None)),
            difference_ms: Difference {
                per_round,
                min: spread.min_ms,
                median: spread.median_ms,
                max: spread.max_ms,
            },
            faster,
        }
    };
    let label = if rounds as usize >= MIN_REPEATS_FOR_SPREAD {
        Label::Measured
    } else {
        Label::SingleRun
    };
    let wall = judge(runs.iter().map(|r| r.wall_ms).collect(), label);
    let reported: Option<Vec<f64>> = runs.iter().map(|r| r.frame_ms).collect();
    (wall, reported.map(|times| judge(times, Label::Reported)))
}

/// The rounds that the readings show as disturbed: one reading from before each round and one
/// from after the last.
pub fn disturbed(readings: &[Reading]) -> Vec<u32> {
    let Some(first) = readings.first() else {
        return Vec::new();
    };
    let spoils = |r: &Reading| {
        !matches!(r.load_percent, Maybe::Known(load) if load <= LOAD_LIMIT)
            || r.system != first.system
            || r.power_plan != first.power_plan
            || r.cards.len() != first.cards.len()
            || r.cards.iter().zip(&first.cards).any(|(now, then)| {
                (&now.name, &now.driver) != (&then.name, &then.driver)
                    || now.power_profile != then.power_profile
                    || now.power_limit_w != then.power_limit_w
            })
    };
    (1u32..)
        .zip(readings.windows(2))
        .filter(|(_, around)| around.iter().any(spoils))
        .map(|(round, _)| round)
        .collect()
}

/// What to compare, on what, and where to put the results.
pub struct TimeRequest<'a> {
    pub dataset: &'a Path,
    pub sequence: &'a str,
    pub a: System,
    pub b: System,
    /// A new or empty folder.
    pub out: &'a Path,
    pub rounds: usize,
    pub warm_up: u32,
    /// Stops an outside command that runs longer.
    pub time_limit: Option<TimeLimit>,
    /// Must be a lock file when a system uses the card.
    pub gate: Gate,
    /// The command that reads the card in place of the built-in reader.
    pub card_probe: Option<&'a [String]>,
}

/// One system with its folder and what its runs have written so far.
struct Contender<'a> {
    system: &'a System,
    job: Job,
    job_path: PathBuf,
    log: PathBuf,
    /// The frame hashes of its first run.
    first: Option<Vec<String>>,
    repeatable: bool,
}

impl Contender<'_> {
    /// One run; returns its wall time and reported frame time.
    fn start(
        &mut self,
        sequence: &LoadedSequence,
        warm_up: u32,
        time_limit: Option<TimeLimit>,
        claim: Option<&Claim>,
    ) -> std::result::Result<(f64, Option<f64>), Failure> {
        let started = Launch {
            system: self.system,
            job: &self.job,
            job_path: &self.job_path,
            log: &self.log,
            pilot: None,
            time_limit,
            claim,
        }
        .once(sequence, true)?;
        let times = started.result.frame_ms;
        let mut listed = times.iter().flatten().enumerate();
        if let Some((i, t)) = listed.find(|(_, t)| !(0.0..=MAX_FRAME_MS).contains(*t)) {
            return Err(Failure::Check(Error(format!(
                "{}: frame_ms[{i}] is {t}; a reported time must be from 0 to {MAX_FRAME_MS}",
                self.job.out_dir.join(RESULT_FILE).display()
            ))));
        }
        if let Some(hashes) = started.hashes {
            self.repeatable &= *self.first.get_or_insert_with(|| hashes.clone()) == hashes;
        }
        let frame_ms = times.map(|t| median_after(&t, warm_up));
        Ok((started.wall_ms, frame_ms))
    }
}

/// The same failure, with the system and the round named in front of its message.
fn in_run(failure: Failure, side: Side, round: u32) -> Failure {
    let name = |e: Error| Error(format!("system {side}, round {round}: {e}"));
    match failure {
        Failure::Check(e) => Failure::Check(name(e)),
        Failure::Input(e) => Failure::Input(name(e)),
    }
}

/// Runs two systems in turn on a sequence and writes `timing.json`.
pub fn time(request: &TimeRequest) -> std::result::Result<TimingRecord, Failure> {
    if !(1..=MAX_ROUNDS).contains(&request.rounds) {
        let message = format!(
            "--rounds must be between 1 and {MAX_ROUNDS}, got {}",
            request.rounds
        );
        return Err(Error(message).into());
    }
    let systems = [(Side::A, &request.a), (Side::B, &request.b)];
    for (side, system) in systems {
        match system {
            System::Builtin { name } => {
                name.parse::<Builtin>()
                    .map_err(|e| Error(format!("--{side}: {e}")))?;
            }
            System::Command { argv, .. } if argv.is_empty() => {
                let message = format!("--{side} is empty; it needs a system");
                return Err(Error(message).into());
            }
            System::Command { .. } => {}
        }
    }
    let gpu = systems
        .iter()
        .any(|(_, s)| matches!(s, System::Command { gpu: true, .. }));
    let lock = match &request.gate {
        _ if !gpu => None,
        Gate::Lock(file) => Some(file),
        Gate::Pilot => {
            return Err(Error::new(
                "--gpu needs --card-lock FILE here, because pilot cannot hold a claim over \
                 several runs",
            )
            .into())
        }
    };
    let dataset = absolute(request.dataset)?;
    let sequence = LoadedSequence::read(&dataset, request.sequence)?;
    if request.warm_up >= sequence.entry.frames {
        let message = format!(
            "--warm-up must be less than the {} frames of the sequence, got {}",
            sequence.entry.frames, request.warm_up
        );
        return Err(Error(message).into());
    }
    require_empty(request.out)?;
    // The claim and the first reading come before anything is written.
    let claim = lock.map(|file| Claim::take(file)).transpose()?;
    let mut readings = Vec::new();
    if let Some(claim) = &claim {
        let first = card::read(request.card_probe)?;
        claim.admit(&first)?;
        first.require_identity()?;
        readings.push(first);
    }
    std::fs::create_dir_all(request.out)
        .map_err(|e| Error(format!("{}: {e}", request.out.display())))?;
    let out = absolute(request.out)?;
    let contender = |(side, system): (Side, _)| -> Result<Contender> {
        let dir = out.join(side.to_string());
        let job = make_job(&dataset, &sequence.entry, &dir.join("out"))?;
        let job_path = dir.join("job.json");
        write_file(&job_path, to_json(&job)?.as_bytes())?;
        Ok(Contender {
            system,
            job,
            job_path,
            log: dir.join("system.log"),
            first: None,
            repeatable: true,
        })
    };
    let [a, b] = systems;
    let mut contenders = [contender(a)?, contender(b)?];
    let mut start = |system: Side, round: u32| {
        contenders[system as usize]
            .start(
                &sequence,
                request.warm_up,
                request.time_limit,
                claim.as_ref(),
            )
            .map(|(wall_ms, frame_ms)| TimedRun {
                round,
                system,
                wall_ms,
                frame_ms,
            })
            .map_err(|failure| in_run(failure, system, round))
    };

    let mut uncounted = Vec::new();
    let mut runs = Vec::new();
    for round in 1..=request.rounds as u32 {
        let order = order(round);
        for &system in &order[..2] {
            uncounted.push(start(system, round)?);
        }
        for system in order {
            runs.push(start(system, round)?);
        }
        if claim.is_some() {
            readings.push(card::read(request.card_probe)?);
        }
    }

    let [a, b] = &contenders;
    let frames = Repeats {
        a_repeatable: a.repeatable,
        b_repeatable: b.repeatable,
        a_equals_b: a.first == b.first,
    };
    let disturbed = disturbed(&readings);
    let (wall, frame) = results(&runs, &frames, &disturbed);
    let record = TimingRecord {
        schema: TIMING_SCHEMA.to_string(),
        sequence: a.job.sequence.clone(),
        a: request.a.clone(),
        b: request.b.clone(),
        warm_up: request.warm_up,
        claim: if claim.is_some() {
            ClaimKind::CardLock
        } else {
            ClaimKind::None
        },
        uncounted,
        runs,
        frames,
        wall,
        frame,
        readings,
        disturbed,
    };
    write_file(&out.join(TIMING_FILE), to_json(&record)?.as_bytes())?;
    Ok(record)
}
