//! The built-in reference upscalers (SPEC.md section 9). They read a job file
//! like any other system under test and see nothing that a real one would not.

use crate::bail;
use crate::dataset::{read_picture, write_file};
use crate::error::{Error, Result};
use crate::harness::{frame_file, Job, SutResult, RESULT_FILE, RESULT_SCHEMA};
use crate::image::{Image, Transfer};
use crate::kernel::Kernel;
use crate::npy::Npy;
use crate::recipe::to_json;
use crate::resample::{resize, Boundary};
use crate::temporal::sample_bilinear;
use crate::truth::Flow;
use std::path::Path;
use std::str::FromStr;

/// A built-in system with its settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Builtin {
    /// Every frame on its own, resized with this kernel.
    Spatial(Kernel),
    /// Bilinear frames blended with the last output, which follows the motion.
    Accumulate {
        /// Share of the last output, 0 to 1.
        alpha: f64,
        /// Limit the last output to the colours around the pixel in the new frame.
        clamp: bool,
    },
}

impl FromStr for Builtin {
    type Err = Error;

    fn from_str(name: &str) -> Result<Builtin> {
        let accumulate = |alpha: &str, clamp: bool| match alpha.parse::<f64>() {
            Ok(alpha) if (0.0..=1.0).contains(&alpha) => Ok(Builtin::Accumulate { alpha, clamp }),
            _ => bail!("system \"{name}\": ALPHA must be a number from 0 to 1, got \"{alpha}\""),
        };
        match name.split(':').collect::<Vec<_>>()[..] {
            ["nearest"] => Ok(Builtin::Spatial(Kernel::Box)),
            ["bilinear"] => Ok(Builtin::Spatial(Kernel::Triangle)),
            ["bicubic"] => Ok(Builtin::Spatial(Kernel::Cubic { a: -0.5 })),
            ["lanczos3"] => Ok(Builtin::Spatial(Kernel::Lanczos { lobes: 3 })),
            ["accumulate", alpha] => accumulate(alpha, false),
            ["accumulate", alpha, "clamp"] => accumulate(alpha, true),
            _ => bail!(
                "no built-in system \"{name}\"; there are nearest, bilinear, bicubic, lanczos3, \
                 accumulate:ALPHA and accumulate:ALPHA:clamp"
            ),
        }
    }
}

/// Runs a built-in system on a job: writes every frame and the result file.
pub fn run_builtin(name: &str, job: &Job) -> Result<SutResult> {
    let system: Builtin = name.parse()?;
    let mut last: Option<Image> = None;
    for frame in &job.frames {
        let input = read_picture(&frame.input, job.transfer)?;
        require_size(&frame.input, (input.width, input.height), job.in_size)?;
        require_finite(&frame.input, &input.data)?;
        if let Some(last) = last.as_ref().filter(|last| last.channels != input.channels) {
            bail!(
                "{}: the frame has {} channels, the frames before it have {}",
                frame.input.display(),
                input.channels,
                last.channels
            );
        }
        let output = match system {
            Builtin::Spatial(kernel) => upscale(&input, &kernel, job.out_size, frame.jitter),
            Builtin::Accumulate { alpha, clamp } => {
                let new = upscale(&input, &Kernel::Triangle, job.out_size, frame.jitter);
                match (&last, &frame.mv) {
                    (Some(last), Some(path)) => {
                        let mv = Flow::from_npy(Npy::read(path)?)
                            .map_err(|e| Error(format!("{}: {e}", path.display())))?;
                        require_size(path, (mv.width, mv.height), job.in_size)?;
                        require_finite(path, &mv.data)?;
                        let flow = upscale_motion(&mv, job.out_size);
                        blend(&new, last, &flow, alpha, clamp)
                    }
                    _ => new,
                }
            }
        };
        let path = job.out_dir.join(frame_file(frame.index));
        write_file(&path, &Npy::from_image(&output).encode())?;
        last = Some(output);
    }
    let result = SutResult {
        schema: RESULT_SCHEMA.to_string(),
        transfer: job.transfer,
        frame_ms: None,
        notes: Some(format!("gtbench built-in CPU reference system {name}")),
    };
    write_file(&job.out_dir.join(RESULT_FILE), to_json(&result)?.as_bytes())?;
    Ok(result)
}

fn require_size(path: &Path, found: (usize, usize), job: [usize; 2]) -> Result<()> {
    if [found.0, found.1] != job {
        bail!(
            "{}: the array is {}x{}, the job's in_size is {}x{}",
            path.display(),
            found.0,
            found.1,
            job[0],
            job[1]
        );
    }
    Ok(())
}

fn require_finite(path: &Path, samples: &[f32]) -> Result<()> {
    if let Some(v) = samples.iter().find(|v| !v.is_finite()) {
        bail!("{}: the array holds a {v}", path.display());
    }
    Ok(())
}

/// Input pixel `i` was sampled at `i + 0.5 + jitter`, so reading at a shift of
/// `-jitter` puts every sample back where it was taken.
fn upscale(input: &Image, kernel: &Kernel, [w, h]: [usize; 2], jitter: [f64; 2]) -> Image {
    resize(
        input,
        kernel,
        w,
        h,
        false,
        -jitter[0],
        -jitter[1],
        Boundary::Clamp,
    )
}

/// Motion vectors for the output grid, in output pixels.
fn upscale_motion(mv: &Flow, [w, h]: [usize; 2]) -> Flow {
    let axis = |c: usize| {
        let plane = Image::from_fn(mv.width, mv.height, 1, Transfer::Linear, |x, y, _| {
            mv.data[(y * mv.width + x) * 2 + c]
        });
        upscale(&plane, &Kernel::Triangle, [w, h], [0.0, 0.0])
    };
    let (dx, dy) = (axis(0), axis(1));
    let scale_x = w as f64 / mv.width as f64;
    let scale_y = h as f64 / mv.height as f64;
    let mut flow = Flow::new(w, h);
    for y in 0..h {
        for x in 0..w {
            flow.set(
                x,
                y,
                (f64::from(dx.get(x, y, 0)) * scale_x) as f32,
                (f64::from(dy.get(x, y, 0)) * scale_y) as f32,
            );
        }
    }
    flow
}

/// `(1 - alpha) * new + alpha * history`, the history read from `last` along the motion.
fn blend(new: &Image, last: &Image, flow: &Flow, alpha: f64, clamp: bool) -> Image {
    let planes: Vec<Image> = (0..last.channels)
        .map(|c| {
            Image::from_fn(last.width, last.height, 1, last.transfer, |x, y, _| {
                last.get(x, y, c)
            })
        })
        .collect();
    new.map(|x, y, c, v| {
        let v = f64::from(v);
        let (dx, dy) = flow.get(x, y);
        let from_x = x as f64 + 0.5 + f64::from(dx);
        let from_y = y as f64 + 0.5 + f64::from(dy);
        let mut history = sample_bilinear(&planes[c], from_x, from_y).unwrap_or(v);
        if clamp {
            let (lo, hi) = neighbourhood(new, x, y, c);
            history = history.clamp(lo, hi);
        }
        ((1.0 - alpha) * v + alpha * history) as f32
    })
}

/// Smallest and largest value of one channel in the 3 x 3 pixels around `(x, y)`.
fn neighbourhood(img: &Image, x: usize, y: usize, c: usize) -> (f64, f64) {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for j in y.saturating_sub(1)..=(y + 1).min(img.height - 1) {
        for i in x.saturating_sub(1)..=(x + 1).min(img.width - 1) {
            let v = f64::from(img.get(i, j, c));
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    (lo, hi)
}
