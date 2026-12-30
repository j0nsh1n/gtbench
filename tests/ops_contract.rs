//! What recipes and manifests rely on: JSON spelling, parameter checks,
//! transfer rules, repeatability and the pipeline record.

use gtbench::filter::Window;
use gtbench::image::{Image, Transfer};
use gtbench::kernel::Kernel;
use gtbench::ops::{run_pipeline, Chroma, ImpulseKind, Op, OpCtx, OpRecord};
use gtbench::resample::Boundary;
use gtbench::rng::{derive_key, Stream};
use serde_json::{json, Value};

const CTX: OpCtx = OpCtx {
    seed: 9,
    item_id: "contract",
    op_index: 0,
    frame: 0,
};

fn picture(transfer: Transfer) -> Image {
    Image::from_fn(24, 20, 3, transfer, |x, y, c| {
        ((x * 5 + y * 3 + c * 11) % 40) as f32 / 40.0
    })
}

fn parse(v: Value) -> Result<Op, serde_json::Error> {
    serde_json::from_value(v)
}

fn resize(kernel: Kernel) -> Op {
    Op::Resize {
        kernel,
        out_width: 10,
        out_height: 7,
        antialias: false,
        phase_x: 0.25,
        phase_y: -0.5,
        boundary: Boundary::Wrap,
    }
}

/// Every variant with its full JSON spelling.
fn all_ops() -> Vec<(Op, Value)> {
    let sized = |kernel: Value| {
        json!({"op": "resize", "kernel": kernel, "out_width": 10, "out_height": 7,
               "antialias": false, "phase_x": 0.25, "phase_y": -0.5, "boundary": "wrap"})
    };
    vec![
        (Op::ToLinear, json!({"op": "to_linear"})),
        (Op::ToSrgb, json!({"op": "to_srgb"})),
        (
            Op::Clip { lo: 0.1, hi: 0.9 },
            json!({"op": "clip", "lo": 0.1, "hi": 0.9}),
        ),
        (
            Op::GaussianNoise { sigma: 0.1 },
            json!({"op": "gaussian_noise", "sigma": 0.1}),
        ),
        (
            Op::PoissonNoise { peak: 50.0 },
            json!({"op": "poisson_noise", "peak": 50.0}),
        ),
        (
            Op::PoissonGaussianNoise {
                peak: 50.0,
                read_sigma: 0.01,
            },
            json!({"op": "poisson_gaussian_noise", "peak": 50.0, "read_sigma": 0.01}),
        ),
        (
            Op::ImpulseNoise {
                p: 0.2,
                kind: ImpulseKind::RandomValue,
                salt_fraction: 0.25,
                per_channel: true,
            },
            json!({"op": "impulse_noise", "p": 0.2, "kind": "random_value",
                   "salt_fraction": 0.25, "per_channel": true}),
        ),
        (
            Op::CorrelatedGaussianNoise {
                sigma: 0.1,
                blur_sigma: 1.5,
            },
            json!({"op": "correlated_gaussian_noise", "sigma": 0.1, "blur_sigma": 1.5}),
        ),
        (
            Op::SigmaRampNoise {
                sigma_left: 0.0,
                sigma_right: 0.1,
            },
            json!({"op": "sigma_ramp_noise", "sigma_left": 0.0, "sigma_right": 0.1}),
        ),
        (resize(Kernel::Box), sized(json!({"kind": "box"}))),
        (resize(Kernel::Triangle), sized(json!({"kind": "triangle"}))),
        (
            resize(Kernel::Cubic { a: -0.75 }),
            sized(json!({"kind": "cubic", "a": -0.75})),
        ),
        (resize(Kernel::Mitchell), sized(json!({"kind": "mitchell"}))),
        (
            resize(Kernel::Lanczos { lobes: 3 }),
            sized(json!({"kind": "lanczos", "lobes": 3})),
        ),
        (
            Op::JpegLike {
                quality: 40,
                chroma: Chroma::Half,
                grid_x: 3,
                grid_y: 5,
            },
            json!({"op": "jpeg_like", "quality": 40, "chroma": "420", "grid_x": 3, "grid_y": 5}),
        ),
        (
            Op::Quantize { bits: 5 },
            json!({"op": "quantize", "bits": 5}),
        ),
        (
            Op::GaussianBlur { sigma: 1.5 },
            json!({"op": "gaussian_blur", "sigma": 1.5}),
        ),
        (
            Op::Unsharp {
                sigma: 1.0,
                amount: 0.7,
            },
            json!({"op": "unsharp", "sigma": 1.0, "amount": 0.7}),
        ),
        (
            Op::SincLowpass {
                cutoff: 0.2,
                half_taps: 6,
                window: Window::Hann,
            },
            json!({"op": "sinc_lowpass", "cutoff": 0.2, "half_taps": 6, "window": "hann"}),
        ),
    ]
}

fn wanted_transfer(op: &Op) -> Transfer {
    match op {
        Op::ToLinear | Op::JpegLike { .. } => Transfer::Srgb,
        _ => Transfer::Linear,
    }
}

// ---- JSON ----

#[test]
fn every_operator_round_trips_with_the_spec_spelling() {
    for (op, spelled) in all_ops() {
        assert_eq!(serde_json::to_value(&op).unwrap(), spelled);
        assert_eq!(parse(spelled.clone()).unwrap(), op);
        let text = serde_json::to_string(&op).unwrap();
        assert_eq!(serde_json::from_str::<Op>(&text).unwrap(), op);
        assert_eq!(spelled["op"], op.name());
    }
}

#[test]
fn unknown_fields_are_errors_everywhere() {
    for (_, mut spelled) in all_ops() {
        if spelled.get("kernel").is_some() {
            let mut odd = spelled.clone();
            odd["kernel"]["sharpness"] = json!(1);
            assert!(parse(odd.clone()).is_err(), "{odd}");
        }
        spelled["sgima"] = json!(0.1);
        assert!(parse(spelled.clone()).is_err(), "{spelled}");
    }
    assert!(parse(json!({"op": "gaussian_nose", "sigma": 0.1})).is_err());
    assert!(parse(json!({"op": "gaussian_noise"})).is_err());
}

#[test]
fn optional_fields_have_the_stated_defaults() {
    let op = parse(json!({"op": "impulse_noise", "p": 0.1, "kind": "salt_pepper"})).unwrap();
    let want = Op::ImpulseNoise {
        p: 0.1,
        kind: ImpulseKind::SaltPepper,
        salt_fraction: 0.5,
        per_channel: false,
    };
    assert_eq!(op, want);

    let op = parse(json!({"op": "resize", "kernel": {"kind": "cubic"},
                          "out_width": 4, "out_height": 3}));
    let want = Op::Resize {
        kernel: Kernel::Cubic { a: -0.5 },
        out_width: 4,
        out_height: 3,
        antialias: true,
        phase_x: 0.0,
        phase_y: 0.0,
        boundary: Boundary::Reflect,
    };
    assert_eq!(op.unwrap(), want);

    let op = parse(json!({"op": "jpeg_like", "quality": 75})).unwrap();
    let want = Op::JpegLike {
        quality: 75,
        chroma: Chroma::Full,
        grid_x: 0,
        grid_y: 0,
    };
    assert_eq!(op, want);
}

// ---- parameter and transfer checks ----

// 100000 times 1e15 is more events than a 64-bit count holds; the result used to be about 18447.
#[test]
fn shot_noise_refuses_counts_beyond_two_to_the_53() {
    let op = parse(json!({"op": "poisson_noise", "peak": 1e15})).unwrap();
    let mut img = picture(wanted_transfer(&op));
    img.data[0] = 100_000.0;
    let e = op.apply(&img, &CTX).unwrap_err().0;
    assert!(e.starts_with("poisson_noise") && e.contains("2^53"), "{e}");
}

#[test]
fn bad_parameters_name_the_field() {
    let kernel = json!({"kind": "box"});
    let cases = [
        (json!({"op": "clip", "lo": 1.0, "hi": 0.0}), "lo"),
        (json!({"op": "gaussian_noise", "sigma": -0.1}), "sigma"),
        (json!({"op": "poisson_noise", "peak": 0.0}), "peak"),
        (
            json!({"op": "poisson_gaussian_noise", "peak": 9.0, "read_sigma": -1.0}),
            "read_sigma",
        ),
        (
            json!({"op": "impulse_noise", "p": 1.5, "kind": "salt_pepper"}),
            "p",
        ),
        (
            json!({"op": "impulse_noise", "p": 0.5, "kind": "salt_pepper", "salt_fraction": -0.1}),
            "salt_fraction",
        ),
        (
            json!({"op": "correlated_gaussian_noise", "sigma": 0.1, "blur_sigma": 0.0}),
            "blur_sigma",
        ),
        (
            json!({"op": "sigma_ramp_noise", "sigma_left": 0.1, "sigma_right": -0.1}),
            "sigma_right",
        ),
        (
            json!({"op": "resize", "kernel": kernel, "out_width": 0, "out_height": 3}),
            "out_width",
        ),
        (
            json!({"op": "resize", "kernel": kernel, "out_width": 3, "out_height": 16_385}),
            "out_height",
        ),
        (
            json!({"op": "resize", "kernel": {"kind": "lanczos", "lobes": 0},
                   "out_width": 2, "out_height": 3}),
            "lobes",
        ),
        (json!({"op": "jpeg_like", "quality": 0}), "quality"),
        (json!({"op": "jpeg_like", "quality": 101}), "quality"),
        (
            json!({"op": "jpeg_like", "quality": 50, "grid_x": 8}),
            "grid_x",
        ),
        (
            json!({"op": "jpeg_like", "quality": 50, "grid_y": 8}),
            "grid_y",
        ),
        (json!({"op": "quantize", "bits": 0}), "bits"),
        (json!({"op": "quantize", "bits": 17}), "bits"),
        (json!({"op": "gaussian_blur", "sigma": 0.0}), "sigma"),
        (json!({"op": "gaussian_blur", "sigma": 1e15}), "sigma"),
        (json!({"op": "gaussian_blur", "sigma": 1e-170}), "sigma"),
        (
            json!({"op": "unsharp", "sigma": 300.0, "amount": 1.0}),
            "sigma",
        ),
        (
            json!({"op": "correlated_gaussian_noise", "sigma": 0.1, "blur_sigma": 1e15}),
            "blur_sigma",
        ),
        (
            json!({"op": "sinc_lowpass", "cutoff": 0.2, "half_taps": u64::MAX, "window": "rect"}),
            "half_taps",
        ),
        (
            json!({"op": "resize", "kernel": {"kind": "lanczos", "lobes": u32::MAX},
                   "out_width": 2, "out_height": 3}),
            "lobes",
        ),
        (
            json!({"op": "sinc_lowpass", "cutoff": 0.6, "half_taps": 3, "window": "rect"}),
            "cutoff",
        ),
    ];
    for (spelled, field) in cases {
        let op = parse(spelled.clone()).unwrap();
        let e = op.validate().unwrap_err().0;
        assert!(e.contains(&format!("{field} must be")), "{spelled}: {e}");
        assert!(e.starts_with(op.name()), "{e}");
        let img = picture(wanted_transfer(&op));
        assert_eq!(op.apply(&img, &CTX).unwrap_err().0, e);
    }
    let nan = Op::Unsharp {
        sigma: 1.0,
        amount: f64::NAN,
    };
    assert!(nan.validate().unwrap_err().0.contains("amount"));
    for (op, _) in all_ops() {
        op.validate().unwrap();
    }
}

#[test]
fn transfer_rules_are_enforced() {
    let fails = |op: &Op, transfer| {
        let e = op.apply(&picture(transfer), &CTX).unwrap_err().0;
        assert!(e.starts_with(op.name()), "{e}");
        e
    };
    let shot = Op::PoissonNoise { peak: 10.0 };
    assert!(fails(&shot, Transfer::Srgb).contains("needs Linear"));
    let shot = Op::PoissonGaussianNoise {
        peak: 10.0,
        read_sigma: 0.1,
    };
    assert!(fails(&shot, Transfer::Srgb).contains("needs Linear"));
    let jpeg = parse(json!({"op": "jpeg_like", "quality": 50})).unwrap();
    assert!(fails(&jpeg, Transfer::Linear).contains("needs Srgb"));
    assert!(fails(&Op::ToLinear, Transfer::Linear).contains("already Linear"));
    assert!(fails(&Op::ToSrgb, Transfer::Srgb).contains("already Srgb"));

    let twice = run_pipeline(
        &picture(Transfer::Srgb),
        &[Op::ToLinear, Op::ToLinear],
        1,
        "x",
        0,
    );
    assert!(twice.unwrap_err().0.starts_with("step 1: to_linear"));
}

#[test]
fn pictures_without_usable_samples_are_refused() {
    let op = Op::GaussianNoise { sigma: 0.1 };
    let empty = Image::new(0, 4, 1, Transfer::Linear);
    assert!(op.apply(&empty, &CTX).unwrap_err().0.contains("no pixels"));
    let mut bad = picture(Transfer::Linear);
    bad.set(3, 2, 1, f32::NAN);
    let e = op.apply(&bad, &CTX).unwrap_err().0;
    assert!(e.contains("x 3, y 2 is NaN"), "{e}");
}

// ---- repeatability ----

#[test]
fn equal_inputs_give_equal_bits_and_noise_depends_on_every_key_part() {
    let changed_contexts = [
        OpCtx { seed: 10, ..CTX },
        OpCtx {
            item_id: "contract2",
            ..CTX
        },
        OpCtx { op_index: 1, ..CTX },
        OpCtx { frame: 1, ..CTX },
    ];
    for (op, _) in all_ops() {
        let img = picture(wanted_transfer(&op));
        let first = op.apply(&img, &CTX).unwrap();
        let hash = first.image.sample_hash();
        assert_eq!(op.apply(&img, &CTX).unwrap().image.sample_hash(), hash);
        let random = op.name().ends_with("noise");
        assert_eq!(!first.keys.is_empty(), random, "{}", op.name());
        for ctx in &changed_contexts {
            let other = op.apply(&img, ctx).unwrap().image.sample_hash();
            assert_eq!(other != hash, random, "{} with {ctx:?}", op.name());
        }
    }
}

// ---- clip and conversions ----

#[test]
fn clip_limits_values_and_counts_the_changed_share() {
    let img = Image::from_fn(5, 1, 1, Transfer::Linear, |x, _, _| {
        [-0.5, 0.0, 0.1, 0.6, 2.0][x]
    });
    let op = Op::Clip { lo: 0.0, hi: 0.1 };
    let a = op.apply(&img, &CTX).unwrap();
    // 0.1 as a 32-bit float is just above 0.1, yet its stored value does not change.
    assert_eq!(a.image.data, [0.0, 0.0, 0.1, 0.1, 0.1]);
    assert_eq!(a.truth["clipped_fraction"], 0.6);
    let again = op.apply(&a.image, &CTX).unwrap();
    assert_eq!(again.truth["clipped_fraction"], 0.0);
}

#[test]
fn conversions_retag_and_convert() {
    let img = Image::from_fn(1, 1, 1, Transfer::Srgb, |_, _, _| 0.5);
    let lin = Op::ToLinear.apply(&img, &CTX).unwrap().image;
    assert_eq!(lin.transfer, Transfer::Linear);
    // ((0.5 + 0.055) / 1.055)^2.4 = 0.214041.
    assert!((lin.get(0, 0, 0) - 0.214_041).abs() < 1e-6);
    let back = Op::ToSrgb.apply(&lin, &CTX).unwrap().image;
    assert_eq!(back.transfer, Transfer::Srgb);
    assert!((back.get(0, 0, 0) - 0.5).abs() < 1e-6);
}

// ---- pipeline ----

#[test]
fn the_pipeline_records_every_step() {
    let ops = [
        Op::ToLinear,
        Op::PoissonGaussianNoise {
            peak: 200.0,
            read_sigma: 0.01,
        },
        Op::ToSrgb,
        parse(json!({"op": "impulse_noise", "p": 0.05, "kind": "salt_pepper"})).unwrap(),
        Op::Quantize { bits: 8 },
    ];
    let img = picture(Transfer::Srgb);
    let out = run_pipeline(&img, &ops, 77, "item-a", 4).unwrap();

    use Transfer::{Linear, Srgb};
    let transfers = [
        (Srgb, Linear),
        (Linear, Linear),
        (Linear, Srgb),
        (Srgb, Srgb),
        (Srgb, Srgb),
    ];
    let mut by_hand = img;
    for (i, record) in out.records.iter().enumerate() {
        assert_eq!(record.index as usize, i);
        assert_eq!(record.op, ops[i]);
        assert_eq!((record.transfer_in, record.transfer_out), transfers[i]);
        let ctx = OpCtx {
            seed: 77,
            item_id: "item-a",
            op_index: i as u32,
            frame: 4,
        };
        let step = ops[i].apply(&by_hand, &ctx).unwrap();
        assert_eq!(record.truth, step.truth);
        by_hand = step.image;
    }
    assert_eq!(out.records.len(), ops.len());
    assert_eq!(out.image, by_hand);

    let key = |purpose| Stream::new(derive_key(77, "item-a", 1, purpose)).key_hex();
    let keys: Vec<(&str, &str)> = out.records[1]
        .keys
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    assert_eq!(keys, [("read", &*key("read")), ("shot", &*key("shot"))]);

    let aux: Vec<(u32, &str)> = out
        .aux
        .iter()
        .map(|a| (a.op_index, a.name.as_str()))
        .collect();
    assert_eq!(aux, [(3, "impulse_mask"), (4, "band_edges")]);
    assert_eq!(out.records[3].aux, ["impulse_mask"]);
    assert!(out.records[0].aux.is_empty());
}

#[test]
fn records_survive_json() {
    let ops = [
        Op::GaussianNoise { sigma: 0.1 },
        parse(json!({"op": "jpeg_like", "quality": 60})).unwrap(),
    ];
    let out = run_pipeline(&picture(Transfer::Srgb), &ops, 1, "r", 0).unwrap();
    for record in &out.records {
        let value = serde_json::to_value(record).unwrap();
        let back: OpRecord = serde_json::from_value(value).unwrap();
        assert_eq!(&back, record);
    }
}

#[test]
fn an_empty_pipeline_returns_the_picture() {
    let img = picture(Transfer::Linear);
    let out = run_pipeline(&img, &[], 1, "e", 0).unwrap();
    assert_eq!(out.image, img);
    assert!(out.records.is_empty() && out.aux.is_empty());
}
