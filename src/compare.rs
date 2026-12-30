//! Judging a score file against an accepted one (SPEC.md section 9.2).

use crate::bail;
use crate::error::Result;
use crate::recipe::ItemId;
use crate::suite::Scores;
use crate::temporal::TemporalReport;

/// How much worse than the baseline a figure may be before it counts.
#[derive(Clone, Debug, PartialEq)]
pub struct Allowances {
    /// Share of the baseline that an error figure may grow by.
    pub relative: f64,
    /// Least room of `error_rms`, `residual_rms`, `shimmer_rms`, `flicker_rms` and the age figures.
    pub error_floor: f64,
    /// Decibels `psnr_db` may fall by.
    pub psnr_db: f64,
    /// Amount `ssim` may fall by.
    pub ssim: f64,
}

impl Default for Allowances {
    fn default() -> Self {
        Allowances {
            relative: 0.05,
            error_floor: 0.0005,
            psnr_db: 0.1,
            ssim: 0.002,
        }
    }
}

/// What makes a figure worse.
#[derive(Clone, Copy)]
enum Sense {
    Higher,
    Lower,
}

struct Figure {
    name: &'static str,
    read: fn(&TemporalReport) -> Option<f64>,
    /// Judged only on sequences in which pixels are uncovered.
    only_uncovered: bool,
    sense: Sense,
    /// The room around the baseline value.
    room: fn(&Allowances, f64) -> f64,
}

fn error_room(a: &Allowances, baseline: f64) -> f64 {
    (a.relative * baseline).max(a.error_floor)
}

fn psnr_room(a: &Allowances, _: f64) -> f64 {
    a.psnr_db
}

fn ssim_room(a: &Allowances, _: f64) -> f64 {
    a.ssim
}

/// A row for an error, judged whenever the baseline has it.
const fn error_figure(name: &'static str, read: fn(&TemporalReport) -> Option<f64>) -> Figure {
    Figure {
        name,
        read,
        only_uncovered: false,
        sense: Sense::Higher,
        room: error_room,
    }
}

/// A row for the error at one age, judged only where pixels were uncovered.
const fn age_figure(name: &'static str, read: fn(&TemporalReport) -> Option<f64>) -> Figure {
    Figure {
        only_uncovered: true,
        ..error_figure(name, read)
    }
}

/// The table of SPEC.md section 9.2, in the order that worse figures are reported.
const FIGURES: [Figure; 10] = [
    error_figure("error_rms", |r| r.error_rms),
    error_figure("residual_rms", |r| r.residual_rms),
    error_figure("shimmer_rms", |r| r.shimmer_rms),
    error_figure("flicker_rms", |r| r.flicker_rms),
    Figure {
        name: "psnr_db",
        // A null is an infinite PSNR: every frame equals its reference.
        read: |r| Some(r.psnr_db.unwrap_or(f64::INFINITY)),
        only_uncovered: false,
        sense: Sense::Lower,
        room: psnr_room,
    },
    Figure {
        name: "ssim",
        read: |r| r.ssim,
        only_uncovered: false,
        sense: Sense::Lower,
        room: ssim_room,
    },
    age_figure("age_curve[0]", |r| r.age_curve.first().copied().flatten()),
    age_figure("age_curve[1]", |r| r.age_curve.get(1).copied().flatten()),
    age_figure("age_curve[2]", |r| r.age_curve.get(2).copied().flatten()),
    age_figure("age_curve[3]", |r| r.age_curve.get(3).copied().flatten()),
];

impl Figure {
    /// The baseline's value, when this figure is judged for that report.
    fn judged(&self, baseline: &TemporalReport) -> Option<f64> {
        if self.only_uncovered && baseline.uncovered_pixels == 0 {
            return None;
        }
        (self.read)(baseline)
    }

    /// The last value that is not worse than `baseline`.
    fn limit(&self, allowances: &Allowances, baseline: f64) -> f64 {
        let room = (self.room)(allowances, baseline);
        match self.sense {
            Sense::Higher => baseline + room,
            Sense::Lower => baseline - room,
        }
    }

    fn passes(&self, current: f64, limit: f64) -> bool {
        match self.sense {
            Sense::Higher => current <= limit,
            Sense::Lower => current >= limit,
        }
    }
}

/// One figure that is worse than its baseline allows.
#[derive(Clone, Debug, PartialEq)]
pub struct Worse {
    pub sequence: ItemId,
    pub figure: &'static str,
    /// `None` when the new file lacks a figure that the baseline has.
    pub current: Option<f64>,
    pub baseline: f64,
    /// The worst value that would still pass.
    pub limit: f64,
}

/// What a comparison found.
#[derive(Clone, Debug, PartialEq)]
pub struct Comparison {
    /// How many figures were judged, the worse ones included.
    pub judged: usize,
    /// Ordered by sequence id, then by the table.
    pub worse: Vec<Worse>,
}

/// Judges `current` against `baseline`; fails when the two cannot be compared.
pub fn compare(current: &Scores, baseline: &Scores, allowances: &Allowances) -> Result<Comparison> {
    require_comparable(current, baseline)?;
    let mut result = Comparison {
        judged: 0,
        worse: Vec::new(),
    };
    // The ids are equal, so the two maps run in step.
    for ((id, now), (_, was)) in current.sequences.iter().zip(&baseline.sequences) {
        for figure in &FIGURES {
            let Some(before) = figure.judged(was) else {
                continue;
            };
            result.judged += 1;
            let limit = figure.limit(allowances, before);
            let after = (figure.read)(now);
            if !after.is_some_and(|after| figure.passes(after, limit)) {
                result.worse.push(Worse {
                    sequence: id.clone(),
                    figure: figure.name,
                    current: after,
                    baseline: before,
                    limit,
                });
            }
        }
    }
    Ok(result)
}

/// Fails, naming the first difference, unless the files measure the same thing.
fn require_comparable(current: &Scores, baseline: &Scores) -> Result<()> {
    let differs = |field: &str, now: String, was: String| -> Result<()> {
        bail!("the score files cannot be compared: {field} is {now}, the baseline's is {was}")
    };
    let (now, was) = (&current.checker, &baseline.checker);
    // Text that is equal is a value that is equal: f64 prints in a form that reads back to the same bits.
    let plain = [
        (
            "manifest_sha256",
            current.manifest_sha256.clone(),
            baseline.manifest_sha256.clone(),
        ),
        ("spec", current.spec.clone(), baseline.spec.clone()),
        ("scoring", current.scoring.clone(), baseline.scoring.clone()),
        (
            "checker.window",
            now.window.to_string(),
            was.window.to_string(),
        ),
        (
            "checker.ghost_lags",
            now.ghost_lags.to_string(),
            was.ghost_lags.to_string(),
        ),
        (
            "checker.ghost_tau",
            now.ghost_tau.to_string(),
            was.ghost_tau.to_string(),
        ),
        (
            "checker.max_age",
            now.max_age.to_string(),
            was.max_age.to_string(),
        ),
    ];
    if let Some((field, now, was)) = plain.into_iter().find(|(_, now, was)| now != was) {
        differs(field, now, was)?;
    }
    if let Some(id) = baseline
        .sequences
        .keys()
        .find(|id| !current.sequences.contains_key(*id))
    {
        bail!(
            "the score files cannot be compared: sequence \"{id}\" is missing, the baseline has it"
        );
    }
    if let Some(id) = current
        .sequences
        .keys()
        .find(|id| !baseline.sequences.contains_key(*id))
    {
        bail!(
            "the score files cannot be compared: sequence \"{id}\" is extra, the baseline lacks it"
        );
    }
    for ((id, now), (_, was)) in current.sequences.iter().zip(&baseline.sequences) {
        if now.uncovered_pixels != was.uncovered_pixels {
            differs(
                &format!("sequence \"{id}\": uncovered_pixels"),
                now.uncovered_pixels.to_string(),
                was.uncovered_pixels.to_string(),
            )?;
        }
    }
    Ok(())
}
