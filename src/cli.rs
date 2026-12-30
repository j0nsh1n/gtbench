//! The command-line tool (SPEC.md section 10): reads the arguments, calls the library, says what happened.

use crate::bail;
use crate::card::Gate;
use crate::compare::{compare, Allowances, Worse};
use crate::dataset::{build, require_empty, require_name, verify, write_file};
use crate::error::{Error, Result};
use crate::harness::{
    read_result, run, write_heatmaps, write_maps, Failure, Job, Label, LoadedSequence, RunRequest,
    System, TimeLimit, HEATMAP_MAX, RESULT_FILE,
};
use crate::image::Transfer;
use crate::recipe::{to_json, Recipe};
use crate::split::{export, Rule};
use crate::suite::{run_suite, Scores, SuiteRequest, SCORES_FILE};
use crate::sut::run_builtin;
use crate::temporal::{TemporalOptions, TemporalReport};
use crate::timing::{self, undecided, Comparison, TimeRequest, TimingRecord, DEFAULT_ROUNDS};
use std::collections::BTreeMap;
use std::ffi::OsString;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::str::FromStr;

type Outcome = std::result::Result<(), Failure>;

/// A flag and the name of its value; `None` for a flag that is only present or absent.
type Flag = (&'static str, Option<&'static str>);

struct Command {
    name: &'static str,
    /// The arguments that are not flags, in order.
    operands: &'static [&'static str],
    flags: &'static [Flag],
    /// Whether the checker's settings are accepted too.
    checker: bool,
    usage: &'static str,
    action: fn(&Args) -> Outcome,
}

const CHECKER_FLAGS: &[Flag] = &[
    ("--window", Some("N")),
    ("--ghost-lags", Some("K")),
    ("--ghost-tau", Some("X")),
    ("--max-age", Some("A")),
];

/// The flags that may be given more than once.
const REPEATABLE: &[&str] = &["--not-in"];

const COMMANDS: &[Command] = &[
    Command {
        name: "gen",
        operands: &["RECIPE"],
        flags: &[("--out", Some("DIR"))],
        checker: false,
        usage: "gen RECIPE --out DIR",
        action: gen_command,
    },
    Command {
        name: "verify",
        operands: &["DIR"],
        flags: &[("--regenerate", None)],
        checker: false,
        usage: "verify DIR [--regenerate]",
        action: verify_command,
    },
    Command {
        name: "export-training",
        operands: &["DATASET"],
        flags: &[("--not-in", Some("TEST")), ("--out", Some("DIR"))],
        checker: false,
        usage: "export-training DATASET --not-in TEST [--not-in TEST ...] --out DIR",
        action: export_training_command,
    },
    Command {
        name: "temporal",
        operands: &[],
        flags: &[
            ("--dataset", Some("DIR")),
            ("--sequence", Some("ID")),
            ("--outputs", Some("OUT")),
            ("--report", Some("FILE")),
            ("--heatmaps", Some("DIR")),
            ("--maps", Some("DIR")),
        ],
        checker: true,
        usage: "temporal --dataset DIR --sequence ID --outputs OUT [--report FILE] [--heatmaps DIR] [--maps DIR] [CHECKER]",
        action: temporal_command,
    },
    Command {
        name: "run",
        operands: &[],
        flags: &[
            ("--dataset", Some("DIR")),
            ("--sequence", Some("ID")),
            ("--builtin", Some("NAME")),
            ("--sut", Some("COMMAND")),
            ("--gpu", None),
            ("--out", Some("RUN")),
            ("--repeats", Some("N")),
            ("--maps", None),
            ("--time-limit", Some("S")),
            ("--card-lock", Some("FILE")),
            ("--card-probe", Some("COMMAND")),
        ],
        checker: true,
        usage: "run --dataset DIR --sequence ID (--builtin NAME | --sut COMMAND [--gpu [--card-lock FILE] [--card-probe COMMAND]]) --out RUN [--repeats N] [--maps] [--time-limit S] [CHECKER]",
        action: run_command,
    },
    Command {
        name: "suite",
        operands: &[],
        flags: &[
            ("--dataset", Some("DIR")),
            ("--builtin", Some("NAME")),
            ("--sut", Some("COMMAND")),
            ("--gpu", None),
            ("--out", Some("RUN")),
            ("--maps", None),
            ("--time-limit", Some("S")),
            ("--card-lock", Some("FILE")),
            ("--card-probe", Some("COMMAND")),
        ],
        checker: true,
        usage: "suite --dataset DIR (--builtin NAME | --sut COMMAND [--gpu [--card-lock FILE] [--card-probe COMMAND]]) --out RUN [--maps] [--time-limit S] [CHECKER]",
        action: suite_command,
    },
    Command {
        name: "time",
        operands: &[],
        flags: &[
            ("--dataset", Some("DIR")),
            ("--sequence", Some("ID")),
            ("--a", Some("SYSTEM")),
            ("--b", Some("SYSTEM")),
            ("--gpu", None),
            ("--out", Some("RUN")),
            ("--rounds", Some("N")),
            ("--warm-up", Some("W")),
            ("--time-limit", Some("S")),
            ("--card-lock", Some("FILE")),
            ("--card-probe", Some("COMMAND")),
        ],
        checker: false,
        usage: "time --dataset DIR --sequence ID --a SYSTEM --b SYSTEM --out RUN [--rounds N] [--warm-up W] [--time-limit S] [--gpu --card-lock FILE [--card-probe COMMAND]]",
        action: time_command,
    },
    Command {
        name: "compare",
        operands: &["SCORES", "BASELINE"],
        flags: &[],
        checker: false,
        usage: "compare SCORES BASELINE",
        action: compare_command,
    },
    Command {
        name: "sut",
        operands: &["NAME"],
        flags: &[("--job", Some("JOB"))],
        checker: false,
        usage: "sut NAME --job JOB",
        action: sut_command,
    },
];

const NOTES: &str = "\
CHECKER is any of
  --window N       frames in the shimmer window, best the jitter period (default 8)
  --ghost-lags K   older frames in the ghost fit (default 4)
  --ghost-tau X    smallest change that enters the ghost fit (default 0.02)
  --max-age A      pixels older than this count as settled (default 16); a
                   sequence of T frames has settled pixels only for A < T - 1

NAME is nearest, bilinear, bicubic, lanczos3, accumulate:ALPHA or accumulate:ALPHA:clamp.
COMMAND is split at spaces and gets --job JOB added. A part with spaces goes in
single or double quotes: --sut \"'C:/My Tools/up.exe' --fast\". The same quote
mark inside is written twice.
SYSTEM is builtin:NAME or a COMMAND.
time runs a and b in N rounds (default 6) of a, b, b, a and b, a, a, b in turn, and
calls one faster only when six or more rounds all say so. --warm-up W leaves the first W reported
frame times of each run out. --gpu marks the COMMANDs and needs --card-lock.
--time-limit S stops an outside command that still runs after S seconds (1 to 86400).

--gpu starts the command through pilot, or with --card-lock FILE under a claim on
FILE, an empty or new file; a card that is more than 10 % busy is then refused.
--card-probe COMMAND reads the card in place of the built-in reader; its last line
of output is one reading as JSON, and it gets no --job.

Exit codes: 0 success, 1 a check failed, 2 wrong usage or input.
";

/// Runs the tool with the arguments that follow its name.
pub fn main(args: impl Iterator<Item = OsString>) -> Outcome {
    let args = args
        .map(|a| {
            a.into_string()
                .map_err(|a| Error(format!("the argument {a:?} is not valid text")))
        })
        .collect::<Result<Vec<String>>>()?;
    let Some((name, rest)) = args.split_first() else {
        return Err(Error::new("no command given; try gtbench help").into());
    };
    if matches!(name.as_str(), "help" | "--help" | "-h") {
        say(&help());
        return Ok(());
    }
    let Some(command) = COMMANDS.iter().find(|c| c.name == name) else {
        return Err(Error(format!("no command \"{name}\"; try gtbench help")).into());
    };
    (command.action)(&Args::parse(command, rest)?)
}

fn help() -> String {
    let mut text =
        String::from("Test data with known faults, and scoring against that knowledge.\n\n");
    for command in COMMANDS {
        text.push_str(&format!("  gtbench {}\n", command.usage));
    }
    text.push('\n');
    text.push_str(NOTES.trim_end());
    text
}

/// Prints a line; a reader that has closed the pipe is no reason to fail.
fn say(line: &str) {
    let _ = writeln!(std::io::stdout(), "{line}");
}

struct Args {
    command: &'static str,
    operands: Vec<String>,
    /// The values of each flag given, in order.
    flags: BTreeMap<&'static str, Vec<String>>,
}

impl Args {
    fn parse(command: &'static Command, args: &[String]) -> Result<Args> {
        let usage = |what: String| Error(format!("{what}; usage: gtbench {}", command.usage));
        let extra: &[Flag] = if command.checker { CHECKER_FLAGS } else { &[] };
        let mut operands = Vec::new();
        let mut flags: BTreeMap<_, Vec<String>> = BTreeMap::new();
        let mut rest = args.iter();
        while let Some(arg) = rest.next() {
            if !arg.starts_with("--") {
                if operands.len() == command.operands.len() {
                    return Err(usage(format!("unexpected argument \"{arg}\"")));
                }
                operands.push(arg.clone());
                continue;
            }
            let known = command.flags.iter().chain(extra).find(|f| f.0 == arg);
            let Some(&(name, value_name)) = known else {
                return Err(usage(format!("unknown flag {arg}")));
            };
            let value = match value_name {
                None => String::new(),
                Some(value_name) => match rest.next() {
                    Some(value) if !value.starts_with("--") => value.clone(),
                    _ => return Err(usage(format!("{name} needs a value {value_name}"))),
                },
            };
            let values = flags.entry(name).or_default();
            if !values.is_empty() && !REPEATABLE.contains(&name) {
                return Err(usage(format!("{name} is given twice")));
            }
            values.push(value);
        }
        if let Some(name) = command.operands.get(operands.len()) {
            return Err(usage(format!("{name} is missing")));
        }
        Ok(Args {
            command: command.name,
            operands,
            flags,
        })
    }

    /// The `i`-th argument that is not a flag; the parser has made sure that there is one.
    fn operand(&self, i: usize) -> &str {
        &self.operands[i]
    }

    fn get(&self, flag: &str) -> Option<&str> {
        self.all(flag).first().map(String::as_str)
    }

    /// Every value of a flag that may be repeated.
    fn all(&self, flag: &str) -> &[String] {
        self.flags.get(flag).map_or(&[], Vec::as_slice)
    }

    fn need(&self, flag: &str) -> Result<&str> {
        match self.get(flag) {
            Some(value) => Ok(value),
            None => bail!("{} needs {flag}; try gtbench help", self.command),
        }
    }

    fn number<T: FromStr>(&self, flag: &str, default: T) -> Result<T> {
        match self.get(flag) {
            None => Ok(default),
            Some(text) => text
                .parse()
                .map_err(|_| Error(format!("{flag}: \"{text}\" is not a number it can take"))),
        }
    }

    fn checker(&self) -> Result<TemporalOptions> {
        let default = TemporalOptions::default();
        let options = TemporalOptions {
            window: self.number("--window", default.window)?,
            ghost_lags: self.number("--ghost-lags", default.ghost_lags)?,
            ghost_tau: self.number("--ghost-tau", default.ghost_tau)?,
            max_age: self.number("--max-age", default.max_age)?,
        };
        // Before any work is done with them.
        options.validate()?;
        Ok(options)
    }
}

fn gen_command(args: &Args) -> Outcome {
    let path = Path::new(args.operand(0));
    let out = Path::new(args.need("--out")?);
    // Before the work, not after it.
    require_empty(out)?;
    let recipe = Recipe::read(path)?;
    let base = path.parent().unwrap_or(Path::new(""));
    let dataset = build(&recipe, base).map_err(|e| Error(format!("{}: {e}", path.display())))?;
    dataset.write(out)?;
    say(&format!(
        "{}: {} stills, {} sequences, {} files",
        out.display(),
        dataset.manifest.stills.len(),
        dataset.manifest.sequences.len(),
        dataset.files.len()
    ));
    Ok(())
}

fn verify_command(args: &Args) -> Outcome {
    let dir = Path::new(args.operand(0));
    let regenerate = args.get("--regenerate").is_some();
    let result = verify(dir, regenerate)?;
    for id in &result.not_remade {
        say(&format!(
            "note: the source picture of still \"{id}\" is not part of the dataset; its stored clean picture was used"
        ));
    }
    if let Some(first) = result.mismatches.first() {
        for mismatch in &result.mismatches {
            say(mismatch);
        }
        return Err(Failure::Check(Error(format!(
            "{}: {} mismatches, the first: {first}",
            dir.display(),
            result.mismatches.len()
        ))));
    }
    let how = if regenerate {
        "match their hashes and the stored recipe"
    } else {
        "match their hashes"
    };
    say(&format!("{}: {} files {how}", dir.display(), result.files));
    Ok(())
}

fn export_training_command(args: &Args) -> Outcome {
    let dataset = Path::new(args.operand(0));
    args.need("--not-in")?;
    let tests: Vec<PathBuf> = args.all("--not-in").iter().map(PathBuf::from).collect();
    let out = Path::new(args.need("--out")?);
    let checked = export(dataset, &tests, out)?;
    let compared = format!(
        "test items: {}, training items of TEST left out: {}",
        checked.test_items, checked.left_out
    );
    let Some(first) = checked.refusals.first() else {
        say(&format!(
            "{}: {} items copied for training; {compared}",
            out.display(),
            checked.items
        ));
        return Ok(());
    };
    for refusal in &checked.refusals {
        say(&refusal.to_string());
    }
    let untried = if first.rule == Rule::Purpose {
        "; the other rules were not tried"
    } else {
        ""
    };
    Err(Failure::Check(Error(format!(
        "{} of {} items may not be used for training; {compared}{untried}",
        checked.refusals.len(),
        checked.items
    ))))
}

fn temporal_command(args: &Args) -> Outcome {
    let dataset = Path::new(args.need("--dataset")?);
    let outputs = Path::new(args.need("--outputs")?);
    let id = args.need("--sequence")?;
    let checker = args.checker()?;
    let maps_dir = args.get("--maps").map(Path::new);
    let heat_dir = args.get("--heatmaps").map(Path::new);
    // Before anything is written.
    if let Some(dir) = heat_dir {
        require_name(dir)?;
    }
    if let Some(dir) = maps_dir {
        require_empty(dir)?;
    }
    let sequence = LoadedSequence::read(dataset, id)?;
    if !outputs.is_dir() {
        return Err(Error(format!("--outputs: {} is not a folder", outputs.display())).into());
    }
    let result_path = outputs.join(RESULT_FILE);
    let transfer = if result_path.exists() {
        read_result(&result_path, sequence.entry.frames)
            .map_err(Failure::Check)?
            .transfer
    } else {
        Transfer::Linear
    };
    let frames = sequence
        .read_outputs(outputs, transfer)
        .map_err(Failure::Check)?;
    let (report, maps) = sequence.score(&frames, &checker)?;
    if let Some(dir) = heat_dir {
        write_heatmaps(&maps, dir)?;
    }
    if let Some(dir) = maps_dir {
        write_maps(&maps, dir)?;
    }
    let text = to_json(&report)?;
    match args.get("--report") {
        Some(file) => {
            write_file(Path::new(file), text.as_bytes())?;
            say(&summary(&report));
        }
        None => say(text.trim_end()),
    }
    Ok(())
}

/// The words of the command that `flag` gives, split at spaces outside quotes. A quoted part ends
/// at the next mark of the same kind, and two of them in a row stand for one. A backslash is an
/// ordinary character, because Windows paths are full of them.
pub fn split_command(flag: &str, text: &str) -> Result<Vec<String>> {
    let mut words = Vec::new();
    let mut word: Option<String> = None;
    let mut rest = text.chars().peekable();
    while let Some(c) = rest.next() {
        match c {
            '\'' | '"' => {
                let word = word.get_or_insert_default();
                loop {
                    match rest.next() {
                        Some(end) if end == c => {
                            if rest.next_if_eq(&c).is_none() {
                                break;
                            }
                            word.push(c);
                        }
                        Some(inside) => word.push(inside),
                        None => bail!("{flag}: a part in quotes does not end: {text}"),
                    }
                }
            }
            c if c.is_whitespace() => words.extend(word.take()),
            c => word.get_or_insert_default().push(c),
        }
    }
    words.extend(word);
    Ok(words)
}

/// The system named by `--builtin`, or by `--sut` with `--gpu`.
fn system_from(args: &Args) -> Result<System> {
    let gpu = args.get("--gpu").is_some();
    match (args.get("--builtin"), args.get("--sut")) {
        (Some(_), None) if gpu => {
            bail!("--gpu goes with --sut; the built-in systems use the CPU")
        }
        (Some(name), None) => Ok(System::Builtin {
            name: name.to_string(),
        }),
        (None, Some(command)) => Ok(System::Command {
            argv: split_command("--sut", command)?,
            gpu,
        }),
        _ => bail!(
            "{} needs one of --builtin NAME and --sut COMMAND",
            args.command
        ),
    }
}

/// How an outside command is started, for `run`, `suite` and `time`.
struct Start {
    time_limit: Option<TimeLimit>,
    gate: Gate,
    card_probe: Option<Vec<String>>,
}

fn start_from(args: &Args, system: &System) -> Result<Start> {
    let time_limit = args.get("--time-limit").map(str::parse).transpose()?;
    if time_limit.is_some() && matches!(system, System::Builtin { .. }) {
        let with = if args.command == "time" {
            "an outside command"
        } else {
            "--sut"
        };
        bail!("--time-limit goes with {with}; the built-in systems run inside this process");
    }
    if !matches!(system, System::Command { gpu: true, .. }) {
        for flag in ["--card-lock", "--card-probe"] {
            if args.get(flag).is_some() {
                bail!("{flag} goes with --gpu");
            }
        }
    }
    let card_probe: Option<Vec<String>> = args
        .get("--card-probe")
        .map(|c| split_command("--card-probe", c))
        .transpose()?;
    if card_probe.as_ref().is_some_and(Vec::is_empty) {
        bail!("--card-probe is empty; it needs the command to run");
    }
    Ok(Start {
        time_limit,
        gate: args
            .get("--card-lock")
            .map_or(Gate::Pilot, |file| Gate::Lock(file.into())),
        card_probe,
    })
}

fn run_command(args: &Args) -> Outcome {
    let system = system_from(args)?;
    let start = start_from(args, &system)?;
    let out = args.need("--out")?;
    let record = run(&RunRequest {
        dataset: Path::new(args.need("--dataset")?),
        sequence: args.need("--sequence")?,
        system,
        out: Path::new(out),
        repeats: args.number("--repeats", 1)?,
        checker: args.checker()?,
        maps: args.get("--maps").is_some(),
        time_limit: start.time_limit,
        gate: start.gate,
        card_probe: start.card_probe.as_deref(),
        claim: None,
    })?;
    say(&summary(&record.report.value));
    let time = &record.wall_time;
    match (time.label, time.spread) {
        (Label::Measured, Some(s)) => say(&format!(
            "wall time {:.1} ms, {:.1} to {:.1} over {} repeats (MEASURED)",
            s.median_ms, s.min_ms, s.max_ms, s.count
        )),
        _ => {
            let times: Vec<String> = time.repeats_ms.iter().map(|t| format!("{t:.1}")).collect();
            say(&format!("wall time {} ms (SINGLE RUN)", times.join(", ")));
        }
    }
    say(&format!(
        "{out}: run.json, frames in out/, heatmaps/ (brightest colour: {HEATMAP_MAX} or more)"
    ));
    Ok(())
}

fn suite_command(args: &Args) -> Outcome {
    let system = system_from(args)?;
    let start = start_from(args, &system)?;
    let out = args.need("--out")?;
    let scores = run_suite(&SuiteRequest {
        dataset: Path::new(args.need("--dataset")?),
        system,
        out: Path::new(out),
        checker: args.checker()?,
        maps: args.get("--maps").is_some(),
        time_limit: start.time_limit,
        gate: start.gate,
        card_probe: start.card_probe.as_deref(),
    })?;
    for (id, report) in &scores.sequences {
        say(&format!("{id}: {}", summary(report)));
    }
    say(&Path::new(out).join(SCORES_FILE).display().to_string());
    Ok(())
}

/// The system that `flag`, which is `--a` or `--b`, names.
fn timed_system(args: &Args, flag: &str, gpu: bool) -> Result<System> {
    let text = args.need(flag)?;
    Ok(match text.strip_prefix("builtin:") {
        Some(name) => System::Builtin {
            name: name.to_string(),
        },
        None => System::Command {
            argv: split_command(flag, text)?,
            gpu,
        },
    })
}

fn time_command(args: &Args) -> Outcome {
    let gpu = args.get("--gpu").is_some();
    let a = timed_system(args, "--a", gpu)?;
    let b = timed_system(args, "--b", gpu)?;
    // The flags for an outside command hold when either system is one.
    let outside = match a {
        System::Command { .. } => &a,
        System::Builtin { .. } => &b,
    };
    if gpu && matches!(outside, System::Builtin { .. }) {
        return Err(
            Error::new("--gpu goes with a command; the built-in systems use the CPU").into(),
        );
    }
    let start = start_from(args, outside)?;
    let out = args.need("--out")?;
    let record = timing::time(&TimeRequest {
        dataset: Path::new(args.need("--dataset")?),
        sequence: args.need("--sequence")?,
        a,
        b,
        out: Path::new(out),
        rounds: args.number("--rounds", DEFAULT_ROUNDS)?,
        warm_up: args.number("--warm-up", 0)?,
        time_limit: start.time_limit,
        gate: start.gate,
        card_probe: start.card_probe.as_deref(),
    })?;
    say(&verdict_line("wall time", &record.wall, &record));
    if let Some(frame) = &record.frame {
        say(&verdict_line("frame time", frame, &record));
    }
    Ok(())
}

/// The median difference of one kind of time, and who is faster or why that is not decided.
fn verdict_line(what: &str, c: &Comparison, record: &TimingRecord) -> String {
    let verdict = match c.faster {
        Some(side) => format!("{side} is faster"),
        None => {
            let why = undecided(
                &c.difference_ms.per_round,
                &record.frames,
                &record.disturbed,
            );
            format!("not decided: {}", why.join("; "))
        }
    };
    let label = match c.label {
        Label::Measured => "MEASURED",
        Label::SingleRun => "SINGLE RUN",
        Label::Computed => "COMPUTED",
        Label::Reported => "REPORTED",
    };
    format!(
        "{what}, b minus a: median {:+.4} ms; {verdict} ({label})",
        c.difference_ms.median
    )
}

fn compare_command(args: &Args) -> Outcome {
    let current = Scores::read(Path::new(args.operand(0)))?;
    let baseline = Scores::read(Path::new(args.operand(1)))?;
    let found = compare(&current, &baseline, &Allowances::default())?;
    for worse in &found.worse {
        say(&worse_line(worse));
    }
    if !found.worse.is_empty() {
        return Err(Failure::Check(Error(format!(
            "{} of {} figures are worse than the baseline",
            found.worse.len(),
            found.judged
        ))));
    }
    say(&format!(
        "{} figures in {} sequences judged, none is worse",
        found.judged,
        current.sequences.len()
    ));
    Ok(())
}

/// `sequence: figure now, baseline then, limit worst-passing`; a missing figure reads `missing`.
fn worse_line(w: &Worse) -> String {
    let figure = |v: f64| {
        if v.is_infinite() {
            "infinite".to_string()
        } else {
            // Six decimals: at four, a value just over its limit reads as equal to it.
            format!("{v:.6}")
        }
    };
    format!(
        "{}: {} {}, baseline {}, limit {}",
        w.sequence,
        w.figure,
        w.current.map_or("missing".to_string(), figure),
        figure(w.baseline),
        figure(w.limit)
    )
}

fn sut_command(args: &Args) -> Outcome {
    let job = Job::read(Path::new(args.need("--job")?))?;
    run_builtin(args.operand(0), &job)?;
    Ok(())
}

/// The main figures on one line; a dash stands for a figure that is not defined here.
fn summary(r: &TemporalReport) -> String {
    let figure = |v: Option<f64>| match v {
        Some(v) if v.is_infinite() => "infinite".to_string(),
        Some(v) => format!("{v:.4}"),
        None => "-".to_string(),
    };
    let recover = r
        .frames_to_recover
        .map_or("-".to_string(), |n| n.to_string());
    format!(
        "error {}, residual {}, persistence {}, ghost weight {}, fresh-pixel penalty {}, \
         frames to recover {recover}, PSNR {} dB, SSIM {}",
        figure(r.error_rms),
        figure(r.residual_rms),
        figure(r.persistence),
        figure(r.ghost_weight),
        figure(r.fresh_penalty),
        figure(r.psnr_db),
        figure(r.ssim)
    )
}
