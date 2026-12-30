//! The built-in upscalers (SPEC.md section 9).

mod dataset_fixture;

use dataset_fixture::{disk_layers, frames, plane, rms, sequence, upscaled, written};
use gtbench::harness::make_job;
use gtbench::image::{Image, Transfer};
use gtbench::kernel::Kernel;
use gtbench::manifest::Manifest;
use gtbench::npy::{Npy, NpyData};
use gtbench::resample::{resize, Boundary};
use gtbench::sut::{run_builtin, Builtin};
use gtbench::truth::status;
use serde_json::json;
use std::path::Path;

const EVERY_PIXEL: fn(usize, usize) -> bool = |_, _| true;

#[test]
fn nearest_repeats_each_input_pixel() {
    let recipe = sequence([24, 16], 2, 1, 0, disk_layers([8, 8], 4));
    let dir = written("nearest", &recipe);
    for (output, input) in upscaled(&dir, "nearest").iter().zip(frames(&dir, "in")) {
        assert_eq!((output.width, output.height), (24, 16));
        let repeated = Image::from_fn(24, 16, 3, Transfer::Linear, |x, y, c| {
            input.get(x / 2, y / 2, c)
        });
        assert_eq!(*output, repeated);
    }
}

/// Brightness per input pixel along x and y of the slope below: one unit over
/// 400 reference pixels at 30 degrees, two reference pixels per input pixel.
const SLOPE: [f64; 2] = [0.866_025_403_784 * 2.0 / 400.0, 0.5 * 2.0 / 400.0];

fn slope_dataset(name: &str) -> std::path::PathBuf {
    let texture = json!({
        "kind": "gradient", "angle": 30, "length": 400, "from": 0, "to": 1
    });
    written(name, &sequence([32, 24], 8, 256, 8, plane(texture)))
}

/// Checks that `output` is the reference plus `miss`, 3 pixels away from the border where no tap is clamped.
///
/// The limit covers rounding to 32 bits only. A reference whose 256 samples
/// averaged 1 / (2 * 256) of a pixel off its centre would miss by
/// 0.002 * 0.00125 = 2.4e-6 on this slope.
fn check_slope(output: &Image, reference: &Image, miss: f64) -> Result<(), String> {
    for y in 3..reference.height - 3 {
        for x in 3..reference.width - 3 {
            let got = f64::from(output.get(x, y, 0)) - f64::from(reference.get(x, y, 0));
            if (got - miss).abs() > 1e-6 {
                return Err(format!("x {x}, y {y}: off by {got}, expected {miss}"));
            }
        }
    }
    Ok(())
}

#[test]
fn bilinear_puts_every_sample_back_where_it_was_taken() {
    let dir = slope_dataset("bilinear-slope");
    let outputs = upscaled(&dir, "bilinear");
    assert_eq!(outputs.len(), 8);
    for (output, reference) in outputs.iter().zip(frames(&dir, "ref")) {
        check_slope(output, &reference, 0.0).unwrap();
    }
}

// With the wrong sign the picture is read 2 * offset too far along the slope.
#[test]
fn the_slope_check_rejects_the_wrong_jitter_sign() {
    let dir = slope_dataset("bilinear-wrong-sign");
    let jitter = &Manifest::read(&dir).unwrap().sequences[0].jitter;
    let references = frames(&dir, "ref");
    for ((input, reference), o) in frames(&dir, "in").iter().zip(&references).zip(jitter) {
        let wrong = resize(
            input,
            &Kernel::Triangle,
            32,
            24,
            false,
            o[0],
            o[1],
            Boundary::Clamp,
        );
        let miss = 2.0 * (o[0] * SLOPE[0] + o[1] * SLOPE[1]);
        assert!(check_slope(&wrong, reference, 0.0).is_err());
        check_slope(&wrong, reference, miss).unwrap();
    }
}

#[test]
fn bicubic_and_lanczos_use_the_kernels_of_the_table() {
    let dir = written(
        "sharp-kernels",
        &sequence([24, 16], 2, 1, 4, disk_layers([8, 8], 4)),
    );
    let jitter = &Manifest::read(&dir).unwrap().sequences[0].jitter;
    for (name, kernel) in [
        ("bicubic", Kernel::Cubic { a: -0.5 }),
        ("lanczos3", Kernel::Lanczos { lobes: 3 }),
    ] {
        let inputs = frames(&dir, "in");
        for ((output, input), o) in upscaled(&dir, name).iter().zip(&inputs).zip(jitter) {
            let expected = resize(input, &kernel, 24, 16, false, -o[0], -o[1], Boundary::Clamp);
            assert_eq!(*output, expected, "{name}");
        }
    }
}

#[test]
fn accumulate_without_history_is_bilinear() {
    let recipe = sequence([24, 16], 4, 1, 4, disk_layers([8, 8], 4));
    let dir = written("accumulate-zero", &recipe);
    let bilinear = upscaled(&dir, "bilinear");
    assert_eq!(upscaled(&dir, "accumulate:0"), bilinear);
    assert_ne!(upscaled(&dir, "accumulate:0.5"), bilinear);
}

// Eight frames sample eight different positions in every input pixel. Their
// average is close to the mean over the pixel, while a single frame shows
// whatever its one position happened to hit.
#[test]
fn accumulating_a_still_scene_beats_a_single_frame() {
    let texture = json!({
        "kind": "value_noise", "cell": 1.5, "seed": 5, "lo": 0.1, "hi": 0.9
    });
    let dir = written(
        "still-detail",
        &sequence([48, 32], 16, 32, 8, plane(texture)),
    );
    let last = &frames(&dir, "ref")[15];
    let error = |system: &str| rms(&upscaled(&dir, system)[15], last, EVERY_PIXEL);
    let (single, accumulated) = (error("bilinear"), error("accumulate:0.9"));
    assert!(accumulated < single, "{accumulated} against {single}");
}

/// Pixels of a frame of the first sequence that were covered one frame earlier.
fn uncovered(dir: &Path, t: usize) -> Vec<bool> {
    let entry = &Manifest::read(dir).unwrap().sequences[0];
    let path = dir.join(&entry.files[t].truth_ref.status.path);
    match Npy::read(&path).unwrap().data {
        NpyData::U8(map) => map.iter().map(|&s| s == status::DISOCCLUDED).collect(),
        _ => panic!("byte map expected"),
    }
}

// Where the bright disk has just left, the history still shows the disk. The
// new frame's neighbourhood is dark there, so the limit throws that history out.
#[test]
fn clamping_the_history_helps_on_uncovered_pixels() {
    let recipe = sequence([64, 32], 6, 8, 8, disk_layers([14, 16], 9));
    let dir = written("uncovered", &recipe);
    let references = frames(&dir, "ref");
    let (plain, clamped) = (
        upscaled(&dir, "accumulate:0.9"),
        upscaled(&dir, "accumulate:0.9:clamp"),
    );
    for t in 1..6 {
        let fresh = uncovered(&dir, t);
        let error = |out: &[Image]| rms(&out[t], &references[t], |x, y| fresh[y * 64 + x]);
        let (plain, clamped) = (error(&plain), error(&clamped));
        assert!(clamped < plain, "frame {t}: {clamped} against {plain}");
    }
}

// The scene moves by 2 reference pixels, which is 1 input pixel, per frame. The
// input frames are then shifted copies, so history that is followed by exactly
// 2 output pixels equals the new frame. Edge pixels repeat at the border and
// travel 2 pixels per frame, hence the margins.
#[test]
fn history_follows_the_motion_in_output_pixels() {
    let layers = json!([{
        "shape": { "kind": "plane" },
        "texture": { "kind": "value_noise", "cell": 3, "seed": 3, "lo": 0, "hi": 1 },
        "motion": { "velocity": [2, 0] }
    }]);
    let dir = written("pan", &sequence([40, 16], 4, 1, 0, layers));
    let inside = |x: usize, _: usize| (10..36).contains(&x);
    let bilinear = upscaled(&dir, "bilinear");
    let accumulated = upscaled(&dir, "accumulate:0.9");
    for t in 1..4 {
        let off = rms(&accumulated[t], &bilinear[t], inside);
        assert!(off < 1e-6, "frame {t}: {off}");
        // Standing still, the last frame would be far from this one.
        assert!(rms(&bilinear[t - 1], &bilinear[t], inside) > 0.05);
    }
}

// A clamp to an empty range and a channel that is not there used to stop the program.
#[test]
fn accumulate_refuses_frames_it_cannot_blend() {
    let recipe = sequence([24, 16], 3, 1, 0, disk_layers([8, 8], 4));
    let dir = written("unblendable", &recipe);
    let entry = &Manifest::read(&dir).unwrap().sequences[0];
    let job = make_job(&dir, entry, &dir.with_file_name("out")).unwrap();
    let second = dir.join(&entry.files[1].input.path);
    let good = std::fs::read(&second).unwrap();
    let mut not_a_number = Image::new(12, 8, 3, Transfer::Linear);
    not_a_number.data.fill(f32::NAN);
    let grey = Image::new(12, 8, 1, Transfer::Linear);
    for (frame, part) in [(not_a_number, "NaN"), (grey, "1 channels")] {
        Npy::from_image(&frame).write(&second).unwrap();
        let message = run_builtin("accumulate:0.9:clamp", &job).unwrap_err().0;
        assert!(message.contains("0001.npy"), "{message}");
        assert!(message.contains(part), "{part} is not in: {message}");
    }
    std::fs::write(&second, good).unwrap();
    run_builtin("accumulate:0.9:clamp", &job).unwrap();
}

#[test]
fn system_names_are_read_strictly() {
    let read = |name: &str| name.parse::<Builtin>();
    let expected = Builtin::Accumulate {
        alpha: 0.9,
        clamp: true,
    };
    assert_eq!(read("accumulate:0.9:clamp"), Ok(expected));
    for name in [
        "",
        "Nearest",
        "bilinear:1",
        "accumulate",
        "accumulate:",
        "accumulate:1.5",
        "accumulate:NaN",
        "accumulate:0.9:clip",
    ] {
        let message = read(name).unwrap_err().0;
        assert!(message.contains(&format!("\"{name}\"")), "{message}");
    }
}
