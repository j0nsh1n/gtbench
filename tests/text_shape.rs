//! The shape `text` (SPEC.md section 4.6): letters, limits, motion and what training may use.

mod dataset_fixture;
mod split_fixture;

use dataset_fixture::{folder, sequence, written};
use gtbench::dataset::verify;
use gtbench::render::frame_truth;
use gtbench::scene::{Color, Layer, Motion, Scene, Shape, Texture};
use gtbench::truth::{status, FrameTruth};
use serde_json::{json, Value};
use split_fixture::{export_into, flat, made, moving, noise, sequences, training};

type Point = [f64; 2];

fn text(text: &str, size: f64, stroke: f64) -> Shape {
    Shape::Text {
        text: text.to_string(),
        size,
        stroke,
    }
}

/// Size 12 and stroke 2: one unit is 2 pixels and the pen reaches 1 pixel.
fn std_text(letters: &str) -> Shape {
    text(letters, 12.0, 2.0)
}

#[track_caller]
fn assert_inside(shape: &Shape, inside: &[Point], outside: &[Point]) {
    for &u in inside {
        assert!(shape.contains(u), "{u:?} should be inside {shape:?}");
    }
    for &u in outside {
        assert!(!shape.contains(u), "{u:?} should be outside {shape:?}");
    }
}

/// The table of SPEC 4.6, read from the file itself, as `(character, strokes)`.
fn spec_table() -> Vec<(char, Vec<Vec<Point>>)> {
    let spec = include_str!("../docs/SPEC.md");
    let section = spec.split("### 4.6 Letters").nth(1).unwrap();
    let section = section.split("\n## 5.").next().unwrap();
    let mut table = Vec::new();
    for row in section.lines().filter(|l| l.starts_with("| `")) {
        let cells: Vec<&str> = row.split('|').map(str::trim).collect();
        for pair in cells[1..cells.len() - 1].chunks(2) {
            let character = pair[0].trim_matches('`').chars().next().unwrap();
            let strokes = pair[1]
                .trim_matches('`')
                .split(" / ")
                .map(|stroke| {
                    stroke
                        .split(' ')
                        .map(|corner| {
                            let n: u32 = corner.parse().unwrap();
                            [f64::from(n / 10), f64::from(n % 10)]
                        })
                        .collect()
                })
                .collect();
            table.push((character, strokes));
        }
    }
    table
}

/// The distance from `p` to the nearest stroke, written without the code under test.
fn distance(strokes: &[Vec<Point>], p: Point) -> f64 {
    let to = |a: Point, b: Point| {
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let length = dx.hypot(dy);
        if length == 0.0 {
            return (p[0] - a[0]).hypot(p[1] - a[1]);
        }
        let along = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / length;
        let along = along.max(0.0).min(length) / length;
        (p[0] - a[0] - along * dx).hypot(p[1] - a[1] - along * dy)
    };
    let mut best = f64::INFINITY;
    for stroke in strokes {
        if let [dot] = stroke[..] {
            best = best.min(to(dot, dot));
        }
        for w in stroke.windows(2) {
            best = best.min(to(w[0], w[1]));
        }
    }
    best
}

#[test]
fn a_stroke_is_drawn_with_a_round_pen() {
    // "L": the stem at x = -4 from y = -6 to 6, the foot at y = 6 from x = -4 to 4.
    assert_inside(
        &std_text("L"),
        &[
            [-4.0, 0.0],
            [-3.1, 0.0],
            [0.0, 6.0],
            [-4.0, -6.9],
            [4.0, 6.0],
        ],
        // (-4.8, -6.8) is 1.13 from the end of the stem: the cap is round, not square.
        &[
            [-2.9, 0.0],
            [4.0, 0.0],
            [-4.8, -6.8],
            [4.0, -6.0],
            [0.0, -6.0],
        ],
    );
    assert_inside(&std_text("F"), &[[4.0, -6.0]], &[[4.0, 6.0]]);
}

#[test]
fn every_letter_is_the_one_of_the_table() {
    let table = spec_table();
    assert_eq!(table.len(), 44);
    // Size 6: one unit is one pixel, and one letter has its top left corner at (-2, -3).
    let radius = 0.73;
    for (character, strokes) in &table {
        let shape = text(&character.to_string(), 6.0, 2.0 * radius);
        for i in 0..=12 {
            for j in 0..=18 {
                let p = [-1.0 + 0.5 * f64::from(i), -1.0 + 0.5 * f64::from(j)];
                let d = distance(strokes, p);
                assert!((d - radius).abs() > 1e-9, "{character} {p:?}");
                assert_eq!(
                    shape.contains([p[0] - 2.0, p[1] - 3.0]),
                    d < radius,
                    "{character} at {p:?}"
                );
            }
        }
    }
}

#[test]
fn the_next_letter_starts_six_units_on() {
    // "II": the block starts at x = -10, the stems are at -6 and 6.
    assert_inside(
        &std_text("II"),
        &[[-6.0, 0.0], [6.0, 0.0], [-3.1, -6.0]],
        &[[0.0, 0.0], [-2.9, -6.0]],
    );
}

#[test]
fn the_next_line_starts_ten_units_down() {
    // 16 units high: stems from y = -16 to -4 and from 4 to 16.
    assert_inside(
        &std_text("I\nI"),
        &[[0.0, 10.0], [0.0, -10.0], [0.0, 3.1], [0.0, -3.1]],
        &[[0.0, 0.0], [0.0, 2.9], [0.0, -2.9]],
    );
}

#[test]
fn every_further_line_starts_ten_units_down() {
    // Four lines are 36 units high, so the block spans y = -36 to 36. The stems start at -36,
    // -16, 4 and 24, each 12 pixels long with its foot at the lower end.
    let block = std_text("L\nL\nL\nL");
    for top in [-36.0, -16.0, 4.0, 24.0] {
        assert_inside(
            &block,
            &[[-4.0, top], [-4.0, top + 6.0], [0.0, top + 12.0]],
            &[[0.0, top], [0.0, top + 6.0], [-4.0, top + 16.0]],
        );
    }
}

#[test]
fn the_block_is_centred_and_every_line_starts_at_its_left_edge() {
    assert_inside(
        &std_text("III\nI"),
        &[[-12.0, -10.0], [0.0, -10.0], [12.0, -10.0], [-12.0, 10.0]],
        &[[0.0, 10.0]],
    );
    // The widest line counts, wherever it stands.
    assert_inside(
        &std_text("I\nIII"),
        &[[-12.0, -10.0], [-12.0, 10.0], [0.0, 10.0], [12.0, 10.0]],
        &[[0.0, -10.0]],
    );
}

#[test]
fn spaces_count_and_punctuation_sits_at_the_foot() {
    assert_inside(
        &std_text("I I"),
        &[[-12.0, 0.0], [12.0, 0.0]],
        &[[0.0, 0.0]],
    );
    assert_inside(&std_text("I "), &[[-6.0, 0.0]], &[[0.0, 0.0]]);
    assert_inside(&std_text("I"), &[[0.0, 0.0]], &[[-6.0, 0.0]]);
    // The comma's tail goes one unit below the block.
    assert_inside(&std_text(","), &[[0.0, 6.0], [-2.0, 8.0], [-2.0, 8.9]], &[]);
    assert_inside(&std_text("."), &[[0.0, 6.0]], &[[0.0, 7.1]]);
}

#[test]
fn letters_do_not_touch_at_the_widest_pen() {
    // "HH" with stroke 4: stems at x = -10, -2, 2 and 10, and (0, 0) is exactly 2 from two of them.
    let shape = text("HH", 12.0, 4.0);
    assert_inside(&shape, &[[0.001, 0.0], [-0.001, 0.0]], &[[0.0, 0.0]]);
    let h = spec_table().into_iter().find(|g| g.0 == 'H').unwrap().1;
    // The two letters in pixels.
    let placed = |left: f64| -> Vec<Vec<Point>> {
        let place = |p: &Point| [left + 2.0 * p[0], -6.0 + 2.0 * p[1]];
        h.iter().map(|s| s.iter().map(place).collect()).collect()
    };
    let (first, second) = (placed(-10.0), placed(2.0));
    for i in -56..=56 {
        for j in -36..=36 {
            let p = [0.25 * f64::from(i), 0.25 * f64::from(j)];
            let (a, b) = (distance(&first, p) < 2.0, distance(&second, p) < 2.0);
            assert!(!(a && b), "{p:?} is under both letters");
            assert_eq!(shape.contains(p), a || b, "{p:?}");
        }
    }
}

fn scene_with(shape: Shape, motion: Motion) -> Scene {
    let layer = |shape, v: f64, motion| Layer {
        shape,
        texture: Texture::Flat {
            color: Color([v; 3]),
        },
        motion,
    };
    Scene {
        width: 40,
        height: 40,
        layers: vec![
            layer(Shape::Plane, 0.1, Motion::default()),
            layer(shape, 0.9, motion),
        ],
    }
}

#[test]
fn limits_are_checked_with_the_scene() {
    let check = |shape: Shape| scene_with(shape, Motion::default()).prepare(1).map(|_| ());
    let long = "A".repeat(1000);
    for good in [text("A", 12.0, 4.0), std_text(&long), std_text(" A ")] {
        assert!(check(good.clone()).is_ok(), "{good:?}");
    }
    let too_long = "A".repeat(1001);
    for (bad, field) in [
        (text("A", 12.0, 4.000_001), "stroke"),
        (text("A", 12.0, 0.0), "stroke"),
        (text("A", 12.0, -1.0), "stroke"),
        (text("A", 0.0, 1.0), "size"),
        (std_text(""), "characters"),
        (std_text(" \n "), "drawn"),
        (std_text(&too_long), "characters"),
        (std_text("a"), "'a'"),
        (std_text("É"), "'É'"),
        (std_text("\t"), "'\\t'"),
        (std_text("A\r\nB"), "'\\r'"),
    ] {
        let error = check(bad.clone()).expect_err(&format!("{bad:?}")).0;
        assert!(
            error.starts_with("layer 1: text ") && error.contains(field),
            "{error}"
        );
    }
}

#[test]
fn json_is_strict() {
    let good = json!({ "kind": "text", "text": "A\nB", "size": 12.0, "stroke": 2.0 });
    let read = |v: &Value| serde_json::from_value::<Shape>(v.clone());
    let shape = read(&good).unwrap();
    assert_eq!(shape, std_text("A\nB"));
    assert_eq!(serde_json::to_value(&shape).unwrap(), good);
    for missing in ["text", "size", "stroke"] {
        let mut bad = good.clone();
        bad.as_object_mut().unwrap().remove(missing);
        assert!(read(&bad).is_err(), "without {missing}");
    }
    let mut bad = good;
    bad["font"] = json!("any");
    assert!(read(&bad).is_err());
}

fn truth_at(scene: &Scene, t: u32) -> FrameTruth {
    frame_truth(&scene.prepare(t + 1).unwrap(), t, 40, 40)
}

fn at_20_20(motion: Motion) -> Motion {
    Motion {
        center: [20.0, 20.0],
        ..motion
    }
}

#[test]
fn moving_letters_uncover_the_background() {
    let motion = at_20_20(Motion {
        velocity: [4.0, 0.0],
        ..Motion::default()
    });
    let truth = truth_at(&scene_with(std_text("I"), motion), 1);
    // Row 20 crosses the stem only: pixels 19 and 20 before, 23 and 24 now.
    let row = 20 * 40;
    for x in [23, 24] {
        assert_eq!(truth.layer[row + x], 1);
        assert_eq!(truth.flow.get(x, 20), (-4.0, 0.0));
        assert_eq!(truth.status[row + x], status::VALID);
    }
    for x in [19, 20] {
        assert_eq!(truth.layer[row + x], 0);
        assert_eq!(truth.status[row + x], status::DISOCCLUDED);
        assert_eq!(truth.flow.get(x, 20), (0.0, 0.0));
    }
    assert_eq!((truth.status[row], truth.age[row]), (status::VALID, 1));
}

#[test]
fn the_gaps_of_a_letter_show_the_background() {
    let still = scene_with(std_text("O"), at_20_20(Motion::default()));
    let truth = truth_at(&still, 3);
    let centre = 20 * 40 + 20;
    assert_eq!(truth.layer[centre], 0);
    assert_eq!(
        (truth.status[centre], truth.age[centre]),
        (status::VALID, 3)
    );
    assert!(truth.layer.contains(&1));
    assert!(!truth.status.contains(&status::DISOCCLUDED));

    let falling = at_20_20(Motion {
        velocity: [0.0, 4.0],
        ..Motion::default()
    });
    let truth = truth_at(&scene_with(std_text("O"), falling), 1);
    let mut on_letter = 0;
    for y in 0..40 {
        for x in 0..40 {
            if truth.layer[y * 40 + x] == 1 {
                assert_eq!(truth.flow.get(x, y), (0.0, -4.0), "{x}, {y}");
                on_letter += 1;
            }
        }
    }
    assert!(on_letter > 0);
}

#[test]
fn turned_letters_follow_the_placement() {
    // A quarter turn takes the end of the foot, local (4, 6), to (-6, 4) from the centre.
    let turned = scene_with(
        std_text("L"),
        at_20_20(Motion {
            angle: 90.0,
            ..Motion::default()
        }),
    );
    let prepared = turned.prepare(1).unwrap();
    assert_eq!(prepared.visible([14.0, 24.0], 0.0).0, 1);
    assert_eq!(prepared.visible([26.0, 24.0], 0.0).0, 0);

    // Spinning, frame 1: pixel (14, 20) is (-5.5, 0.5) from the centre, local (0.5, 5.5)
    // on the foot, which was at (20.5, 25.5) in frame 0.
    let spinning = scene_with(
        std_text("L"),
        at_20_20(Motion {
            spin: 90.0,
            ..Motion::default()
        }),
    );
    let truth = truth_at(&spinning, 1);
    assert_eq!(truth.layer[20 * 40 + 14], 1);
    let (dx, dy) = truth.flow.get(14, 20);
    assert!(
        (dx - 6.0).abs() < 1e-5 && (dy - 5.0).abs() < 1e-5,
        "({dx}, {dy})"
    );
}

fn lettered(background: Value, letters: &str) -> Value {
    json!([
        { "shape": { "kind": "plane" }, "texture": background },
        {
            "shape": { "kind": "text", "text": letters, "size": 6, "stroke": 1 },
            "texture": flat(0.9),
            "motion": { "center": [16, 12], "velocity": [1, 0] }
        }
    ])
}

#[test]
fn a_clip_with_moving_text_regenerates_to_the_same_bytes() {
    let recipe = sequence([40, 24], 3, 4, 4, lettered(flat(0.1), "AB"));
    let dir = written("text-regenerate", &recipe);
    let result = verify(&dir, true).unwrap();
    assert_eq!(result.mismatches, Vec::<String>::new());
}

// Only what SPEC 8.1 promises: the rules `scene` and `random`. Rule 5 on letters is measured, not promised.
#[test]
fn training_rules_know_a_scene_with_text() {
    let line = |name: &str, data: Value, test: Value| {
        let dir = folder(name);
        let data = made(
            &dir,
            "data",
            &sequences(vec![training(moving("d", 2, data))]),
        );
        let test = made(&dir, "test", &sequences(vec![moving("t", 2, test)]));
        export_into(&data, &[&test], &dir.join("out")).out
    };
    let ground = || noise(7, 4.0, 0.05, 0.3);

    let other_text = line(
        "text-random",
        lettered(ground(), "AAAA"),
        lettered(ground(), "XOXO"),
    );
    assert!(other_text.contains(": random, "), "{other_text}");

    let on_flat = line(
        "text-flat",
        lettered(flat(0.1), "AAAA"),
        lettered(flat(0.1), "XOXO"),
    );
    assert!(
        !on_flat.contains(": scene, ") && !on_flat.contains(": random, "),
        "{on_flat}"
    );

    let same = line(
        "text-scene",
        lettered(flat(0.1), "AAAA"),
        lettered(flat(0.1), "AAAA"),
    );
    assert!(same.contains(": scene, "), "{same}");
}
