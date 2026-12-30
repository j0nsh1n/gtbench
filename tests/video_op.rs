//! The operator `video` (SPEC.md section 3.11): code values, chroma siting and limits.

use gtbench::image::{Image, Transfer};
use gtbench::ops::{Applied, Matrix, Op, OpCtx, Range, Siting, Subsampling};
use serde_json::{json, Value};

const CTX: OpCtx = OpCtx {
    seed: 1,
    item_id: "video-tests",
    op_index: 0,
    frame: 0,
};

const MATRICES: [Matrix; 3] = [Matrix::Bt601, Matrix::Bt709, Matrix::Bt2020];
const RANGES: [Range; 2] = [Range::Limited, Range::Full];

/// Every pair of chroma and siting that is allowed.
const LAYOUTS: [(Subsampling, Option<Siting>); 6] = [
    (Subsampling::Cs444, None),
    (Subsampling::Cs422, Some(Siting::Left)),
    (Subsampling::Cs422, Some(Siting::Center)),
    (Subsampling::Cs420, Some(Siting::Left)),
    (Subsampling::Cs420, Some(Siting::Center)),
    (Subsampling::Cs420, Some(Siting::TopLeft)),
];

fn op(
    matrix: Matrix,
    range: Range,
    bits: u8,
    (chroma, siting): (Subsampling, Option<Siting>),
) -> Op {
    Op::Video {
        matrix,
        range,
        bits,
        chroma,
        siting,
    }
}

/// BT.709, limited, 8 bit.
fn usual(layout: (Subsampling, Option<Siting>)) -> Op {
    op(Matrix::Bt709, Range::Limited, 8, layout)
}

fn run(op: Op, img: &Image) -> Applied {
    op.apply(img, &CTX).unwrap()
}

fn picture(width: usize, height: usize, f: impl Fn(usize, usize, usize) -> f64) -> Image {
    Image::from_fn(width, height, 3, Transfer::Srgb, |x, y, c| {
        f(x, y, c) as f32
    })
}

fn colour(rgb: [f64; 3]) -> Image {
    picture(8, 8, |_, _, c| rgb[c])
}

#[track_caller]
fn assert_close(got: &[f64], want: &[f64], tolerance: f64) {
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() <= tolerance, "got {got:?}, want {want:?}");
    }
}

fn pixel(img: &Image, x: usize, y: usize) -> [f64; 3] {
    [0, 1, 2].map(|c| f64::from(img.get(x, y, c)))
}

/// Steps 5 and 7 from the three code values, written apart from the code under test.
fn decoded(codes: [u32; 3], matrix: Matrix, range: Range, bits: u32) -> [f64; 3] {
    let (kr, kb) = match matrix {
        Matrix::Bt601 => (0.299, 0.114),
        Matrix::Bt709 => (0.2126, 0.0722),
        Matrix::Bt2020 => (0.2627, 0.0593),
    };
    let [dy, db, dr] = codes.map(f64::from);
    let (q, m) = (f64::from(1 << (bits - 8)), f64::from((1 << bits) - 1));
    let half = f64::from(1 << (bits - 1));
    let (y, cb, cr) = match range {
        Range::Limited => (
            (dy / q - 16.0) / 219.0,
            (db / q - 128.0) / 224.0,
            (dr / q - 128.0) / 224.0,
        ),
        Range::Full => (dy / m, (db - half) / m, (dr - half) / m),
    };
    let r = y + 2.0 * (1.0 - kr) * cr;
    let b = y + 2.0 * (1.0 - kb) * cb;
    let g = (y - kr * r - kb * b) / (1.0 - kr - kb);
    [r, g, b].map(|v: f64| v.clamp(0.0, 1.0))
}

#[track_caller]
fn assert_codes(rgb: [f64; 3], codes: [u32; 3], matrix: Matrix, range: Range, bits: u8) {
    let applied = run(
        op(matrix, range, bits, (Subsampling::Cs444, None)),
        &colour(rgb),
    );
    let want = decoded(codes, matrix, range, u32::from(bits));
    assert_close(&pixel(&applied.image, 3, 5), &want, 1e-6);
}

const WHITE: [f64; 3] = [1.0, 1.0, 1.0];
const BLACK: [f64; 3] = [0.0, 0.0, 0.0];
const RED: [f64; 3] = [1.0, 0.0, 0.0];
const BLUE: [f64; 3] = [0.0, 0.0, 1.0];

#[test]
fn code_values_of_primaries() {
    for (rgb, codes) in [
        (WHITE, [235, 128, 128]),
        (BLACK, [16, 128, 128]),
        (RED, [63, 102, 240]),
        (BLUE, [32, 240, 118]),
    ] {
        assert_codes(rgb, codes, Matrix::Bt709, Range::Limited, 8);
    }
}

#[test]
fn decoded_values_and_the_share_that_was_clipped() {
    let out = |matrix, rgb| {
        let applied = run(
            op(matrix, Range::Limited, 8, (Subsampling::Cs444, None)),
            &colour(rgb),
        );
        let clipped = applied.truth["clipped_fraction"].as_f64().unwrap();
        (pixel(&applied.image, 0, 0), clipped)
    };
    // G is made from R and B before they are clamped; from the clamped ones it would be 0.002813.
    let (red, clipped) = out(Matrix::Bt709, RED);
    assert_close(&red, &[1.0, 0.002_293, 0.0], 1e-6);
    assert!((clipped - 2.0 / 3.0).abs() < 1e-12, "{clipped}");
    let (blue, clipped) = out(Matrix::Bt709, BLUE);
    assert_close(&blue, &[0.002_756, 0.000_296, 1.0], 1e-6);
    assert!((clipped - 1.0 / 3.0).abs() < 1e-12, "{clipped}");

    assert_close(&out(Matrix::Bt601, RED).0, &[0.997_804, 0.0, 0.0], 1e-6);
    assert_close(
        &out(Matrix::Bt2020, RED).0,
        &[1.0, 0.001_937, 0.004_468],
        1e-6,
    );
    assert_codes(RED, [81, 90, 240], Matrix::Bt601, Range::Limited, 8);
    assert_codes(RED, [74, 97, 240], Matrix::Bt2020, Range::Limited, 8);
}

#[test]
fn range_and_depth() {
    // 255.5 rounds to 256 and is held at 255.
    assert_codes(BLUE, [18, 255, 116], Matrix::Bt709, Range::Full, 8);
    // 0.0722 x 1023 = 73.9; 1023.5 is held at 1023; 512 - 1023 x 0.0722 / 1.5748 = 465.1.
    assert_codes(BLUE, [74, 1023, 465], Matrix::Bt709, Range::Full, 10);
    for (rgb, codes) in [
        (WHITE, [940, 512, 512]),
        (BLACK, [64, 512, 512]),
        (RED, [250, 409, 960]),
    ] {
        assert_codes(rgb, codes, Matrix::Bt709, Range::Limited, 10);
    }
    // 219 x 0.625 + 16 = 152.875, times 4 is 611.5 and rounds up.
    assert_codes(
        [0.625; 3],
        [612, 512, 512],
        Matrix::Bt709,
        Range::Limited,
        10,
    );

    let steps = |range| {
        let truth = run(
            op(Matrix::Bt709, range, 10, (Subsampling::Cs444, None)),
            &colour(RED),
        )
        .truth;
        [
            truth["luma_step"].as_f64().unwrap(),
            truth["chroma_step"].as_f64().unwrap(),
        ]
    };
    assert_close(&steps(Range::Limited), &[1.0 / 876.0, 1.0 / 896.0], 1e-15);
    assert_close(&steps(Range::Full), &[1.0 / 1023.0, 1.0 / 1023.0], 1e-15);
}

#[test]
fn grey_stays_grey() {
    for grey in [0.0, 0.1, 0.3, 0.7, 1.0] {
        let img = picture(5, 3, |_, _, _| grey);
        for matrix in MATRICES {
            for range in RANGES {
                for bits in [8, 10] {
                    for layout in LAYOUTS {
                        let op = op(matrix, range, bits, layout);
                        let applied = run(op.clone(), &img);
                        for rgb in applied.image.data.chunks(3) {
                            assert!(
                                (rgb[0] - rgb[1]).abs() <= 1e-7 && (rgb[2] - rgb[1]).abs() <= 1e-7,
                                "{grey} {op:?}: {rgb:?}"
                            );
                        }
                        assert_eq!(applied.truth["clipped_fraction"], json!(0.0), "{op:?}");
                    }
                }
            }
        }
    }
    let out = run(usual(LAYOUTS[0]), &colour([0.3; 3])).image;
    assert_close(&pixel(&out, 0, 0), &[66.0 / 219.0; 3], 1e-7);
}

// Half a code step of Y and of each colour difference, carried through step 7.
#[test]
fn without_subsampling_the_error_is_bounded_by_the_code_steps() {
    let img = picture(32, 32, |x, y, c| {
        ((x * 37 + y * 101 + c * 59 + x * y * 7) % 256) as f64 / 255.0
    });
    let out = run(usual(LAYOUTS[0]), &img).image;
    let bounds = [0.005_798, 0.003_746, 0.006_425];
    for (i, (a, b)) in out.data.iter().zip(&img.data).enumerate() {
        let error = f64::from((a - b).abs());
        assert!(error <= bounds[i % 3] + 1e-6, "sample {i}: {error}");
    }
}

/// The channels with a colour difference, and the divisor of it in BT.709.
const DIFFERENCES: [(usize, f64); 2] = [(0, 1.5748), (2, 1.8556)];

/// `C_R` or `C_B` of the output at `(x, y)` in code steps: `224 (R - Y) / 1.5748` for red.
fn difference(img: &Image, x: usize, y: usize, (channel, divisor): (usize, f64)) -> f64 {
    let rgb = pixel(img, x, y);
    let [r, g, b] = rgb;
    224.0 * (rgb[channel] - (0.2126 * r + 0.7152 * g + 0.0722 * b)) / divisor
}

/// Grey 0.5, and where `marked` says so, one channel raised by 3/28: 12 code steps of its
/// colour difference, because `(R - Y) / (2 (1 - K_R))` is half of what is added to `R`.
fn step_picture(
    width: usize,
    height: usize,
    channel: usize,
    marked: impl Fn(usize, usize) -> bool,
) -> Image {
    picture(width, height, |x, y, c| {
        if c == channel && marked(x, y) {
            0.5 + 3.0 / 28.0
        } else {
            0.5
        }
    })
}

const LEFT: [f64; 8] = [0.0, 0.0, 0.0, 4.5, 9.0, 10.5, 12.0, 12.0];
const CENTER: [f64; 8] = [0.0, 0.0, 0.0, 3.0, 9.0, 12.0, 12.0, 12.0];

#[test]
fn siting_across() {
    for of in DIFFERENCES {
        let img = step_picture(8, 4, of.0, |x, _| x >= 4);
        for (layout, want) in LAYOUTS[1..].iter().zip([LEFT, CENTER, LEFT, CENTER, LEFT]) {
            let out = run(usual(*layout), &img).image;
            for y in 0..4 {
                let got: Vec<f64> = (0..8).map(|x| difference(&out, x, y, of)).collect();
                assert_close(&got, &want, 1e-3);
            }
        }
    }
}

#[test]
fn siting_down() {
    let whole = [0.0, 0.0, 0.0, 0.0, 12.0, 12.0, 12.0, 12.0];
    for of in DIFFERENCES {
        let img = step_picture(4, 8, of.0, |_, y| y >= 4);
        for (layout, want) in LAYOUTS[1..]
            .iter()
            .zip([whole, whole, CENTER, CENTER, LEFT])
        {
            let out = run(usual(*layout), &img).image;
            for x in 0..4 {
                let got: Vec<f64> = (0..8).map(|y| difference(&out, x, y, of)).collect();
                assert_close(&got, &want, 1e-3);
            }
        }
    }
}

#[test]
fn odd_sizes_keep_their_size() {
    for of in DIFFERENCES {
        let across = step_picture(5, 1, of.0, |x, _| x == 4);
        for (siting, want) in [
            (Siting::Left, [0.0, 0.0, 0.0, 4.5, 9.0]),
            (Siting::Center, [0.0, 0.0, 0.0, 3.0, 9.0]),
        ] {
            let applied = run(usual((Subsampling::Cs422, Some(siting))), &across);
            assert_eq!((applied.image.width, applied.image.height), (5, 1));
            assert_eq!(applied.truth["chroma_width"], json!(3));
            assert_eq!(applied.truth["chroma_height"], json!(1));
            let got: Vec<f64> = (0..5)
                .map(|x| difference(&applied.image, x, 0, of))
                .collect();
            assert_close(&got, &want, 1e-3);
        }
        let down = step_picture(1, 5, of.0, |_, y| y == 4);
        for (siting, want) in [
            (Siting::Left, [0.0, 0.0, 0.0, 3.0, 9.0]),
            (Siting::Center, [0.0, 0.0, 0.0, 3.0, 9.0]),
            (Siting::TopLeft, [0.0, 0.0, 0.0, 4.5, 9.0]),
        ] {
            let applied = run(usual((Subsampling::Cs420, Some(siting))), &down);
            assert_eq!((applied.image.width, applied.image.height), (1, 5));
            assert_eq!(applied.truth["chroma_width"], json!(1));
            assert_eq!(applied.truth["chroma_height"], json!(3));
            let got: Vec<f64> = (0..5)
                .map(|y| difference(&applied.image, 0, y, of))
                .collect();
            assert_close(&got, &want, 1e-3);
        }
    }
    let one = picture(1, 1, |_, _, c| [0.8, 0.3, 0.1][c]);
    let full = run(usual(LAYOUTS[0]), &one).image;
    for layout in &LAYOUTS[1..] {
        let applied = run(usual(*layout), &one);
        assert_eq!(applied.image.le_bytes(), full.le_bytes(), "{layout:?}");
        assert_eq!(applied.truth["chroma_width"], json!(1));
        assert_eq!(applied.truth["chroma_height"], json!(1));
    }
}

#[test]
fn input_is_clamped_and_must_be_encoded() {
    let wild = picture(
        6,
        4,
        |x, y, c| if (x + y + c) % 2 == 0 { -0.5 } else { 1.5 },
    );
    let tame = picture(6, 4, |x, y, c| if (x + y + c) % 2 == 0 { 0.0 } else { 1.0 });
    for layout in LAYOUTS {
        let (applied, calm) = (run(usual(layout), &wild), run(usual(layout), &tame));
        let out = applied.image;
        assert_eq!(out.le_bytes(), calm.image.le_bytes());
        // The clamp of the input is not counted.
        assert_eq!(applied.truth, calm.truth);
        assert!(out.data.iter().all(|v| (0.0..=1.0).contains(v)));
        assert_eq!(out.transfer, Transfer::Srgb);
    }
    let linear = Image::new(4, 4, 3, Transfer::Linear);
    let error = usual(LAYOUTS[0]).apply(&linear, &CTX).unwrap_err().0;
    assert!(error.starts_with("video needs Srgb"), "{error}");
}

fn read(v: &Value) -> Result<Op, String> {
    let op: Op = serde_json::from_value(v.clone()).map_err(|e| e.to_string())?;
    op.validate().map_err(|e| e.0)?;
    Ok(op)
}

#[test]
fn parameters_are_checked_and_spelled_as_in_the_spec() {
    let base =
        json!({ "op": "video", "matrix": "bt709", "range": "limited", "bits": 8, "chroma": "444" });
    let with = |changes: Value| {
        let mut v = base.clone();
        for (name, value) in changes.as_object().unwrap() {
            v[name] = value.clone();
        }
        v
    };
    for matrix in ["bt601", "bt709", "bt2020"] {
        for range in ["limited", "full"] {
            for bits in [8, 10] {
                for (chroma, siting) in [
                    ("444", None),
                    ("422", Some("left")),
                    ("422", Some("center")),
                    ("420", Some("left")),
                    ("420", Some("center")),
                    ("420", Some("top_left")),
                ] {
                    let mut v = with(
                        json!({ "matrix": matrix, "range": range, "bits": bits, "chroma": chroma }),
                    );
                    if let Some(siting) = siting {
                        v["siting"] = json!(siting);
                    }
                    let op = read(&v).unwrap();
                    assert_eq!(serde_json::to_value(&op).unwrap(), v);
                }
            }
        }
    }
    // `null` counts as left out and is not written.
    let op = read(&with(json!({ "siting": null }))).unwrap();
    assert_eq!(serde_json::to_value(&op).unwrap(), base);

    for (changes, field) in [
        (json!({ "siting": "left" }), "siting"),
        (json!({ "chroma": "422" }), "siting"),
        (json!({ "chroma": "420" }), "siting"),
        (json!({ "chroma": "422", "siting": "top_left" }), "top_left"),
        (json!({ "bits": 9 }), "bits"),
        (json!({ "chroma": 420 }), "420"),
        (json!({ "matrix": "bt470" }), "bt470"),
        (json!({ "range": "tv" }), "tv"),
        (json!({ "dither": true }), "dither"),
    ] {
        let error = read(&with(changes)).unwrap_err();
        assert!(error.contains(field), "{error}");
    }
    for missing in ["matrix", "range", "bits", "chroma"] {
        let mut v = base.clone();
        v.as_object_mut().unwrap().remove(missing);
        let error = read(&v).unwrap_err();
        assert!(error.contains(missing), "{error}");
    }
}

#[test]
fn one_channel_is_luma_alone() {
    let grey = Image::from_fn(3, 2, 1, Transfer::Srgb, |_, _, _| 0.3);
    let applied = run(usual((Subsampling::Cs420, Some(Siting::Left))), &grey);
    assert_close(
        &[f64::from(applied.image.get(2, 1, 0))],
        &[66.0 / 219.0],
        1e-7,
    );
    assert_eq!(
        Value::Object(applied.truth),
        json!({ "luma_step": 1.0 / 219.0, "clipped_fraction": 0.0 })
    );
}

#[test]
fn truth_says_where_the_chroma_samples_sit() {
    let img = colour([0.5; 3]);
    for (layout, offsets) in LAYOUTS.iter().zip([
        [0.0, 0.0],
        [0.0, 0.0],
        [0.5, 0.0],
        [0.0, 0.5],
        [0.5, 0.5],
        [0.0, 0.0],
    ]) {
        let truth = run(usual(*layout), &img).truth;
        assert_eq!(truth["offset_x"], json!(offsets[0]), "{layout:?}");
        assert_eq!(truth["offset_y"], json!(offsets[1]), "{layout:?}");
        assert_eq!(truth["k_r"], json!(0.2126));
        assert_eq!(truth["k_b"], json!(0.0722));
    }
}
