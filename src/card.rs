//! A graphics card that other programs use too: the claim on it and the reading of its state (SPEC.md section 9.4).

use crate::bail;
use crate::error::{Error, Result};
use crate::recipe::{from_json, require_schema};
use serde::{Deserialize, Serialize};
use std::cell::Cell;
use std::fs::{File, OpenOptions};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

/// The `schema` value of one reading.
pub const CARD_SCHEMA: &str = "gtbench.card/1";
/// A claimed card is not started on when its load is above this.
pub const LOAD_LIMIT: f64 = 10.0;
/// How long the built-in reader watches the load on Linux; the script for Windows waits as long.
#[cfg(not(windows))]
const LOAD_TIME: Duration = Duration::from_secs(1);
/// The driver's figure still shows a run that has just ended; this lets it fade.
#[cfg(not(windows))]
const SETTLE: Duration = Duration::from_millis(200);
/// How often it looks in that time.
const LOOKS: u32 = 11;
/// A reading that takes longer than this has failed.
pub const READ_LIMIT: Duration = Duration::from_secs(30);

/// How a card run is started.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum Gate {
    /// Through `pilot`, which holds the machine's card lock.
    #[default]
    Pilot,
    /// The harness claims this file itself.
    Lock(PathBuf),
}

/// The claim on a card: a file held open until this and every program that inherited it have closed it.
#[derive(Debug)]
pub struct Claim {
    file: File,
    /// The load is judged once for everything that runs under one claim.
    admitted: Cell<bool>,
}

impl Claim {
    /// Claims `path` without waiting; only an empty file is taken, so that nobody's document is used by mistake.
    pub fn take(path: &Path) -> Result<Claim> {
        let fail = |what: String| Error(format!("--card-lock {}: {what}", path.display()));
        let held = || fail("another program holds it".to_string());
        let mut options = OpenOptions::new();
        options.create(true).read(true).write(true).truncate(false);
        #[cfg(windows)]
        let file = {
            use std::os::windows::fs::OpenOptionsExt;
            /// `ERROR_SHARING_VIOLATION`
            const SHARING: i32 = 32;
            options.share_mode(0).open(path).map_err(|e| {
                if e.raw_os_error() == Some(SHARING) {
                    held()
                } else {
                    fail(e.to_string())
                }
            })?
        };
        #[cfg(not(windows))]
        let file = {
            let file = options.open(path).map_err(|e| fail(e.to_string()))?;
            file.try_lock().map_err(|e| match e {
                std::fs::TryLockError::WouldBlock => held(),
                std::fs::TryLockError::Error(e) => fail(e.to_string()),
            })?;
            file
        };
        let found = file.metadata().map_err(|e| fail(e.to_string()))?;
        // A pipe would be empty too, and a system that reads it would wait for ever.
        if !found.is_file() {
            return Err(fail("this is not an ordinary file".to_string()));
        }
        if found.len() != 0 {
            return Err(fail(
                "the file is not empty; the harness takes only an empty file as a lock".to_string(),
            ));
        }
        Ok(Claim {
            file,
            admitted: Cell::new(false),
        })
    }

    /// The open file as a child's standard input, which reads as empty. It carries the claim
    /// on when the harness is killed.
    pub fn stdin(&self) -> Result<Stdio> {
        Ok(Stdio::from(self.file.try_clone()?))
    }

    /// Refuses a busy or unknown card before the first start under this claim.
    pub fn admit(&self, reading: &Reading) -> Result<()> {
        if self.admitted.get() {
            return Ok(());
        }
        let found = match reading.load_percent {
            Maybe::Known(load) if load <= LOAD_LIMIT => {
                self.admitted.set(true);
                return Ok(());
            }
            Maybe::Known(load) => load.to_string(),
            Maybe::Not(_) => NOT_AVAILABLE.to_string(),
        };
        bail!(
            "--card-lock: load_percent is {found}; a card run starts only when it is known \
             and not above {LOAD_LIMIT}"
        )
    }
}

const NOT_AVAILABLE: &str = "not available";

/// The string that stands for a value the system does not give.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum NotAvailable {
    #[serde(rename = "not available")]
    NotAvailable,
}

/// A value of a reading: known, or `"not available"`. Never a guess and never 0.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Maybe<T> {
    // First, or a text value would swallow the string.
    Not(NotAvailable),
    Known(T),
}

impl<T> From<Option<T>> for Maybe<T> {
    fn from(value: Option<T>) -> Self {
        value.map_or(Maybe::Not(NotAvailable::NotAvailable), Maybe::Known)
    }
}

/// One graphics card in a reading.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Card {
    pub name: Maybe<String>,
    /// Its version.
    pub driver: Maybe<String>,
    pub clock_mhz: Maybe<f64>,
    pub memory_clock_mhz: Maybe<f64>,
    pub temperature_c: Maybe<f64>,
    pub power_w: Maybe<f64>,
    pub power_limit_w: Maybe<f64>,
    pub power_profile: Maybe<String>,
}

/// What a probe prints and a built-in reader finds: a reading before the harness says where it is from.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Measured {
    pub schema: String,
    /// Of the busiest part of the busiest graphics card.
    pub load_percent: Maybe<f64>,
    pub cards: Vec<Card>,
    pub system: Maybe<String>,
    pub power_plan: Maybe<String>,
}

/// Who made a reading.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ReadingSource {
    BuiltIn,
    Probe,
}

/// One reading of the card, `gtbench.card/1`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Reading {
    pub schema: String,
    pub load_percent: Maybe<f64>,
    pub cards: Vec<Card>,
    pub system: Maybe<String>,
    pub power_plan: Maybe<String>,
    pub source: ReadingSource,
}

impl Reading {
    /// A comparison of speeds says what was timed: a card with both a name and a driver, and
    /// the system.
    pub fn require_identity(&self) -> Result<()> {
        let known = |v: &Maybe<String>| matches!(v, Maybe::Known(s) if !s.trim().is_empty());
        if !self
            .cards
            .iter()
            .any(|c| known(&c.name) && known(&c.driver))
        {
            bail!(
                "--card-lock: cards: the first reading has no card with both a name and a driver"
            );
        }
        if !known(&self.system) {
            bail!("--card-lock: system is empty or {NOT_AVAILABLE} in the first reading");
        }
        Ok(())
    }
}

/// The one gate every reading passes, whoever made it.
fn checked(measured: Measured, source: ReadingSource) -> Result<Reading> {
    require_schema(&measured.schema, CARD_SCHEMA)?;
    if let Maybe::Known(load) = measured.load_percent {
        if !(0.0..=100.0).contains(&load) {
            bail!("load_percent must be from 0 to 100, got {load}");
        }
    }
    Ok(Reading {
        schema: measured.schema,
        load_percent: measured.load_percent,
        cards: measured.cards,
        system: measured.system,
        power_plan: measured.power_plan,
        source,
    })
}

/// Reads the card, through `probe` when there is one.
pub fn read(probe: Option<&[String]>) -> Result<Reading> {
    match probe {
        Some(argv) => probe_reading(argv, READ_LIMIT),
        None => built_in_reading(),
    }
}

/// The reading in the last line that the command `argv` prints.
pub fn probe_reading(argv: &[String], limit: Duration) -> Result<Reading> {
    let read = || {
        let printed = output_within(argv, limit)?;
        let Some(line) = printed.trim_end().lines().last() else {
            bail!("it printed nothing");
        };
        checked(from_json(line, "the last line")?, ReadingSource::Probe)
    };
    read().map_err(|e| Error(format!("--card-probe: {e}")))
}

fn built_in_reading() -> Result<Reading> {
    built_in()
        .and_then(|measured| checked(measured, ReadingSource::BuiltIn))
        .map_err(|e| Error(format!("the built-in card reading: {e}")))
}

#[cfg(windows)]
fn built_in() -> Result<Measured> {
    let root = std::env::var_os("SystemRoot").unwrap_or_else(|| r"C:\Windows".into());
    let shell = Path::new(&root).join(r"System32\WindowsPowerShell\v1.0\powershell.exe");
    let mut argv = vec![shell.display().to_string()];
    argv.extend(["-NoProfile", "-NonInteractive", "-Command", WINDOWS_SCRIPT].map(String::from));
    let printed = output_within(&argv, READ_LIMIT)?;
    windows_reading(printed.trim_end().lines().last().unwrap_or(""))
}

#[cfg(not(windows))]
fn built_in() -> Result<Measured> {
    // A card that hangs can keep a read of its files from ever returning.
    let (send, receive) = mpsc::channel();
    std::thread::spawn(move || {
        std::thread::sleep(SETTLE);
        send.send(linux_reading(Path::new("/"), LOAD_TIME))
    });
    receive
        .recv_timeout(READ_LIMIT)
        .map_err(|_| too_long(READ_LIMIT))
}

/// Prints one line of JSON with `null` for what Windows does not give. It reads the counters through
/// their CIM classes, whose names are the same in every language. No double quotes, which the
/// command line would have to escape.
#[cfg(windows)]
const WINDOWS_SCRIPT: &str = r"
$ErrorActionPreference = 'SilentlyContinue'
$ProgressPreference = 'SilentlyContinue'
[Console]::OutputEncoding = New-Object Text.UTF8Encoding $false
$class = 'Win32_PerfRawData_GPUPerformanceCounters_GPUEngine'
$first = @{}
$from = $null
foreach ($x in @(Get-CimInstance $class)) { $first[$x.Name] = [double]$x.UtilizationPercentage; $from = [double]$x.Timestamp_Sys100NS }
Start-Sleep -Seconds 1
$sum = @{}
foreach ($n in @(Get-CimInstance $class)) {
    if ($null -ne $from -and $n.Name -match 'luid_(\w+?_\w+?_phys_\d+_eng_\d+)_engtype_') {
        $time = [double]$n.Timestamp_Sys100NS - $from
        if ($time -gt 0) {
            $sum[$Matches[1]] += 100 * ([double]$n.UtilizationPercentage - [double]$first[$n.Name]) / $time
        }
    }
}
$load = $null
if ($sum.Count) { $load = [math]::Round([math]::Max(0, [math]::Min(100, ($sum.Values | Measure-Object -Maximum).Maximum)), 2) }
$cards = @(foreach ($v in @(Get-CimInstance Win32_VideoController)) { @{ name = $v.Name; driver = $v.DriverVersion } })
$os = Get-CimInstance Win32_OperatingSystem
$system = $null
if ($os) { $system = $os.Caption + ' ' + $os.Version }
$plan = $null
if ([string](& ($env:SystemRoot + '\System32\powercfg.exe') /getactivescheme) -match '([0-9a-fA-F-]{36})(\s+\((.*)\))?') {
    $plan = $Matches[3]
    if (-not $plan) { $plan = $Matches[1] }
}
ConvertTo-Json -Compress -Depth 4 @{ load_percent = $load; cards = $cards; system = $system; power_plan = $plan }
";

/// The line that the Windows script prints. Windows gives no clock, temperature, power or profile.
pub fn windows_reading(line: &str) -> Result<Measured> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Line {
        load_percent: Option<f64>,
        cards: Vec<LineCard>,
        system: Option<String>,
        power_plan: Option<String>,
    }
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct LineCard {
        name: Option<String>,
        driver: Option<String>,
    }
    let line: Line = from_json(line, "what PowerShell printed")?;
    let filled = |s: Option<String>| s.filter(|s| !s.trim().is_empty());
    let cards = line.cards.into_iter().map(|card| Card {
        name: filled(card.name).into(),
        driver: filled(card.driver).into(),
        clock_mhz: None.into(),
        memory_clock_mhz: None.into(),
        temperature_c: None.into(),
        power_w: None.into(),
        power_limit_w: None.into(),
        power_profile: None.into(),
    });
    Ok(Measured {
        schema: CARD_SCHEMA.to_string(),
        load_percent: line.load_percent.into(),
        cards: cards.collect(),
        system: filled(line.system).into(),
        power_plan: filled(line.power_plan).into(),
    })
}

/// The load of one card: the mean of several looks spread over `time`, because one look can fall
/// between two bursts of work. Unknown when any look is.
pub fn mean_load(mut look: impl FnMut() -> Option<f64>, time: Duration) -> Option<f64> {
    let mut sum = 0.0;
    for i in 0..LOOKS {
        if i > 0 {
            std::thread::sleep(time / (LOOKS - 1));
        }
        sum += look()?;
    }
    Some((sum / f64::from(LOOKS) * 100.0).round() / 100.0)
}

/// The performance level, and after a comma the profile that `modes` marks with a star.
fn power_profile(level: Option<String>, modes: Option<String>) -> Option<String> {
    let active = modes.as_deref().and_then(|modes| {
        let (before, _) = modes.split_once('*')?;
        before.split_whitespace().last()
    });
    match (level, active) {
        (Some(level), Some(active)) => Some(format!("{level}, {active}")),
        (level, active) => level.or(active.map(String::from)),
    }
}

/// The reading that the files under `root`, normally `/`, give on Linux; the load is measured for `time`.
pub fn linux_reading(root: &Path, time: Duration) -> Measured {
    let text = |path: &Path| {
        let found = std::fs::read_to_string(path).ok()?;
        Some(found.trim().to_string()).filter(|s| !s.is_empty())
    };
    let release = text(&root.join("proc/sys/kernel/osrelease"));
    let drm = root.join("sys/class/drm");
    let mut numbers: Vec<u32> = std::fs::read_dir(&drm)
        .into_iter()
        .flatten()
        .filter_map(|entry| {
            let name = entry.ok()?.file_name();
            // Not the connectors, such as card0-DP-1.
            name.to_str()?.strip_prefix("card")?.parse().ok()
        })
        .collect();
    numbers.sort_unstable();
    let mut cards = Vec::new();
    let mut busy = Vec::new();
    for number in numbers {
        let device = drm.join(format!("card{number}/device"));
        let Some(vendor) = text(&device.join("vendor")) else {
            continue;
        };
        let mut monitors: Vec<PathBuf> = std::fs::read_dir(device.join("hwmon"))
            .into_iter()
            .flatten()
            .filter_map(|entry| Some(entry.ok()?.path()))
            .collect();
        monitors.sort();
        let sensor = |file: &str, per_unit: f64| {
            monitors
                .iter()
                .find_map(|dir| text(&dir.join(file))?.parse::<f64>().ok())
                .map(|v| v / per_unit)
        };
        let driver = std::fs::read_link(device.join("driver")).ok();
        let driver = driver.as_deref().and_then(Path::file_name);
        cards.push(Card {
            name: text(&device.join("device"))
                .map(|id| format!("{vendor}:{id}"))
                .into(),
            driver: driver
                .zip(release.as_ref())
                .map(|(name, release)| format!("{} {release}", name.to_string_lossy()))
                .into(),
            clock_mhz: sensor("freq1_input", 1e6).into(),
            memory_clock_mhz: sensor("freq2_input", 1e6).into(),
            temperature_c: sensor("temp1_input", 1e3).into(),
            power_w: sensor("power1_average", 1e6)
                .or_else(|| sensor("power1_input", 1e6))
                .into(),
            power_limit_w: sensor("power1_cap", 1e6).into(),
            power_profile: power_profile(
                text(&device.join("power_dpm_force_performance_level")),
                text(&device.join("pp_power_profile_mode")),
            )
            .into(),
        });
        busy.push(device.join("gpu_busy_percent"));
    }
    let look = |path: &PathBuf| mean_load(|| text(path)?.parse().ok(), time);
    // All cards in the same second. With one card's load unknown, which card is the busiest is unknown.
    let load = std::thread::scope(|scope| {
        let looks: Vec<_> = busy.iter().map(|p| scope.spawn(|| look(p))).collect();
        looks
            .into_iter()
            .map(|l| l.join().expect("a look at the load does not panic"))
            .collect::<Option<Vec<f64>>>()
    })
    .and_then(|loads| loads.into_iter().reduce(f64::max));
    let pretty = text(&root.join("etc/os-release")).and_then(|file| {
        let value = file.lines().find_map(|l| l.strip_prefix("PRETTY_NAME="))?;
        Some(value.trim_matches(['"', '\'']).to_string())
    });
    Measured {
        schema: CARD_SCHEMA.to_string(),
        load_percent: load.into(),
        cards,
        system: pretty
            .zip(release)
            .map(|(name, release)| format!("{name}, kernel {release}"))
            .into(),
        power_plan: text(&root.join("sys/firmware/acpi/platform_profile")).into(),
    }
}

/// Waits for `child` for at most `limit`, then stops it and waits for its end; `None` when it was stopped.
pub(crate) fn wait_within(
    child: &mut Child,
    limit: Duration,
) -> std::io::Result<Option<ExitStatus>> {
    let start = Instant::now();
    loop {
        if let Some(status) = child.try_wait()? {
            return Ok(Some(status));
        }
        if start.elapsed() >= limit {
            // It may have ended since the look above; the wait tells either way that it is gone.
            let _ = child.kill();
            child.wait()?;
            return Ok(None);
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

fn too_long(limit: Duration) -> Error {
    Error(format!("it took longer than {} s", limit.as_secs_f64()))
}

/// What the command prints, when it succeeds within `limit`.
fn output_within(argv: &[String], limit: Duration) -> Result<String> {
    let Some((program, args)) = argv.split_first() else {
        bail!("there is no command to run");
    };
    let start = Instant::now();
    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| Error(format!("the command {program:?} did not start: {e}")))?;
    let mut pipe = child.stdout.take().expect("standard output is a pipe");
    // Read while waiting, or a long output would fill the pipe and stop the command. A program
    // that the command left behind can hold the pipe open, so this thread is not joined.
    let (send, receive) = mpsc::channel();
    std::thread::spawn(move || {
        let mut printed = String::new();
        send.send(pipe.read_to_string(&mut printed).map(|_| printed))
    });
    let Some(status) = wait_within(&mut child, limit)? else {
        return Err(too_long(limit));
    };
    if !status.success() {
        bail!("the command {program:?} failed ({status})");
    }
    let printed = receive
        .recv_timeout(limit.saturating_sub(start.elapsed()))
        .map_err(|_| too_long(limit))?;
    Ok(printed?)
}
