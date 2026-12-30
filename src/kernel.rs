//! Resampling kernels `k(t)` (SPEC.md section 3.7).

use crate::bail;
use crate::error::Result;
use serde::{Deserialize, Deserializer, Serialize};
use std::f64::consts::PI;

/// The weight function a resize uses, with its parameters.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Kernel {
    #[serde(deserialize_with = "no_fields")]
    Box,
    #[serde(deserialize_with = "no_fields")]
    Triangle,
    Cubic {
        #[serde(default = "catmull_rom")]
        a: f64,
    },
    #[serde(deserialize_with = "no_fields")]
    Mitchell,
    Lanczos {
        lobes: u32,
    },
}

fn catmull_rom() -> f64 {
    -0.5
}

/// serde lets a variant without fields swallow unknown ones even under
/// `deny_unknown_fields`; reading the rest as an empty struct refuses them.
pub(crate) fn no_fields<'de, D: Deserializer<'de>>(d: D) -> std::result::Result<(), D::Error> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct NoFields {}
    NoFields::deserialize(d).map(|NoFields {}| ())
}

/// `sin(pi t) / (pi t)`, and 1 at 0.
pub fn sinc(t: f64) -> f64 {
    if t == 0.0 {
        1.0
    } else {
        libm::sin(PI * t) / (PI * t)
    }
}

impl Kernel {
    /// The unnormalized weight at distance `t`; 0 outside the radius.
    pub fn eval(&self, t: f64) -> f64 {
        let d = t.abs();
        match *self {
            // Half-open, so a sample midway between two pixels takes exactly one.
            Kernel::Box => {
                if (-0.5..0.5).contains(&t) {
                    1.0
                } else {
                    0.0
                }
            }
            Kernel::Triangle => {
                if d < 1.0 {
                    1.0 - d
                } else {
                    0.0
                }
            }
            Kernel::Cubic { a } => {
                if d <= 1.0 {
                    (a + 2.0) * d * d * d - (a + 3.0) * d * d + 1.0
                } else if d < 2.0 {
                    a * d * d * d - 5.0 * a * d * d + 8.0 * a * d - 4.0 * a
                } else {
                    0.0
                }
            }
            Kernel::Mitchell => {
                let (b, c) = (1.0 / 3.0, 1.0 / 3.0);
                if d < 1.0 {
                    ((12.0 - 9.0 * b - 6.0 * c) * d * d * d
                        + (-18.0 + 12.0 * b + 6.0 * c) * d * d
                        + (6.0 - 2.0 * b))
                        / 6.0
                } else if d < 2.0 {
                    ((-b - 6.0 * c) * d * d * d
                        + (6.0 * b + 30.0 * c) * d * d
                        + (-12.0 * b - 48.0 * c) * d
                        + (8.0 * b + 24.0 * c))
                        / 6.0
                } else {
                    0.0
                }
            }
            Kernel::Lanczos { lobes } => {
                let lobes = f64::from(lobes);
                if d < lobes {
                    sinc(t) * sinc(t / lobes)
                } else {
                    0.0
                }
            }
        }
    }

    /// The distance beyond which the kernel is 0.
    pub fn radius(&self) -> f64 {
        match *self {
            Kernel::Box => 0.5,
            Kernel::Triangle => 1.0,
            Kernel::Cubic { .. } | Kernel::Mitchell => 2.0,
            Kernel::Lanczos { lobes } => f64::from(lobes),
        }
    }

    /// Fails on parameters the formulas do not cover.
    pub fn validate(&self) -> Result<()> {
        match *self {
            Kernel::Cubic { a } if !a.is_finite() => {
                bail!("kernel cubic: a must be a finite number, got {a}")
            }
            Kernel::Lanczos { lobes } if !(1..=16).contains(&lobes) => {
                bail!("kernel lanczos: lobes must be between 1 and 16, got {lobes}")
            }
            _ => Ok(()),
        }
    }
}
