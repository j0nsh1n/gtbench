//! Turning a scene into frames and their ground truth (SPEC.md sections 4.4 and 4.5).

use crate::image::{Image, Transfer};
use crate::scene::{PreparedScene, Vec2};
use crate::truth::{status, FrameTruth};

/// The radical inverse of `i` in `base`: its digits mirrored around the point.
pub fn radical_inverse(mut i: u32, base: u32) -> f64 {
    let (mut f, mut r) = (1.0 / f64::from(base), 0.0);
    while i > 0 {
        r += f * f64::from(i % base);
        i /= base;
        f /= f64::from(base);
    }
    r
}

/// The sub-pixel offset of frame `t` for a jitter period of `period` frames:
/// Halton numbers in bases 2 and 3, centred on the pixel. Each part lies in [-0.5, 0.5).
pub fn jitter_offset(t: u32, period: u32) -> Vec2 {
    let i = 1 + t % period.max(1);
    [radical_inverse(i, 2) - 0.5, radical_inverse(i, 3) - 0.5]
}

/// The `n` sample offsets of a reference pixel: a Hammersley set moved so that
/// its mean is the pixel centre on both axes. Each part lies in (-0.5, 0.5)
/// when `n` is a power of two.
pub fn hammersley(n: usize) -> Vec<Vec2> {
    let inverses: Vec<f64> = (0..n).map(|m| radical_inverse(m as u32, 2)).collect();
    // The radical inverses of 0..n average (n - 1) / (2 n), not one half.
    let mean = inverses.iter().sum::<f64>() / n as f64;
    inverses
        .iter()
        .enumerate()
        .map(|(m, inverse)| [(m as f64 + 0.5) / n as f64 - 0.5, inverse - mean])
        .collect()
}

/// Scene pixels per output pixel, per axis.
fn step(scene: &PreparedScene, out_width: usize, out_height: usize) -> Vec2 {
    [
        scene.scene().width as f64 / out_width as f64,
        scene.scene().height as f64 / out_height as f64,
    ]
}

/// One sample per output pixel at its centre plus `offset` (in output pixels):
/// what a renderer without antialiasing produces. Linear light, three channels.
pub fn render_point(
    scene: &PreparedScene,
    t: u32,
    out_width: usize,
    out_height: usize,
    offset: Vec2,
) -> Image {
    let s = step(scene, out_width, out_height);
    let mut img = Image::new(out_width, out_height, 3, Transfer::Linear);
    for y in 0..out_height {
        for x in 0..out_width {
            let p = [
                (x as f64 + 0.5 + offset[0]) * s[0],
                (y as f64 + 0.5 + offset[1]) * s[1],
            ];
            let (rgb, _) = scene.color(p, f64::from(t));
            for (c, v) in rgb.into_iter().enumerate() {
                img.set(x, y, c, v as f32);
            }
        }
    }
    img
}

/// A reference frame and the pixels in it that mix more than one layer.
pub struct Reference {
    /// Linear light, three channels.
    pub image: Image,
    /// 1 where the samples of the pixel hit more than one layer.
    pub edge: Vec<u8>,
}

/// The mean of `samples` point samples per pixel: an estimate of what an ideal
/// pixel that averages its whole area would record.
pub fn render_reference(
    scene: &PreparedScene,
    t: u32,
    out_width: usize,
    out_height: usize,
    samples: usize,
) -> Reference {
    let s = step(scene, out_width, out_height);
    let offsets = hammersley(samples.max(1));
    let mut image = Image::new(out_width, out_height, 3, Transfer::Linear);
    let mut edge = vec![0u8; out_width * out_height];
    for y in 0..out_height {
        for x in 0..out_width {
            let mut sum = [0.0f64; 3];
            let mut first_layer = None;
            for o in &offsets {
                let p = [
                    (x as f64 + 0.5 + o[0]) * s[0],
                    (y as f64 + 0.5 + o[1]) * s[1],
                ];
                let (rgb, layer) = scene.color(p, f64::from(t));
                for c in 0..3 {
                    sum[c] += rgb[c];
                }
                if *first_layer.get_or_insert(layer) != layer {
                    edge[y * out_width + x] = 1;
                }
            }
            for (c, v) in sum.into_iter().enumerate() {
                image.set(x, y, c, (v / offsets.len() as f64) as f32);
            }
        }
    }
    Reference { image, edge }
}

/// Motion, status, age and layer of every output pixel of frame `t`, taken at
/// unjittered pixel centres. Motion vectors are in output pixels.
pub fn frame_truth(
    scene: &PreparedScene,
    t: u32,
    out_width: usize,
    out_height: usize,
) -> FrameTruth {
    let s = step(scene, out_width, out_height);
    let mut truth = FrameTruth::first_frame(out_width, out_height);
    let layers = &scene.scene().layers;
    for y in 0..out_height {
        for x in 0..out_width {
            let i = y * out_width + x;
            let p = [(x as f64 + 0.5) * s[0], (y as f64 + 0.5) * s[1]];
            let (layer, u) = scene.visible(p, f64::from(t));
            truth.layer[i] = layer as u8;
            if t == 0 {
                continue;
            }
            let motion = &layers[layer].motion;
            // Where the same surface point was `back` frames ago, and whether it could be seen there.
            // The point belongs to its layer in every frame, so only a layer above can hide it;
            // asking the layer's own shape again would let rounding at its edge say otherwise.
            let seen = |back: u32| -> (Vec2, bool, bool) {
                let earlier = f64::from(t - back);
                let q = motion.to_screen(u, earlier);
                let inside = scene.in_frame(q);
                (q, inside, inside && !scene.covered_above(layer, q, earlier))
            };
            let (prev, inside, visible) = seen(1);
            // Placing `u` again, not `p` itself: the round trip through local
            // coordinates is off by rounding, and a layer that does not move must get exactly 0.
            let now = motion.to_screen(u, f64::from(t));
            truth.flow.set(
                x,
                y,
                ((prev[0] - now[0]) / s[0]) as f32,
                ((prev[1] - now[1]) / s[1]) as f32,
            );
            truth.status[i] = if visible {
                status::VALID
            } else if inside {
                status::DISOCCLUDED
            } else {
                status::ENTERED
            };
            let mut age = 0u32;
            while age < t.min(255) && seen(age + 1).2 {
                age += 1;
            }
            truth.age[i] = age as u8;
        }
    }
    truth
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{Color, Layer, Motion, Scene, Shape, Texture};

    fn flat(v: f64) -> Texture {
        Texture::Flat {
            color: Color([v; 3]),
        }
    }

    /// A white disk of radius 10 moving `v` pixels per frame to the right over a still dark background.
    fn disk_scene(v: f64) -> Scene {
        Scene {
            width: 64,
            height: 48,
            layers: vec![
                Layer {
                    shape: Shape::Plane,
                    texture: flat(0.25),
                    motion: Motion::default(),
                },
                Layer {
                    shape: Shape::Disk { radius: 10.0 },
                    texture: flat(1.0),
                    motion: Motion {
                        center: [20.0, 24.0],
                        velocity: [v, 0.0],
                        ..Motion::default()
                    },
                },
            ],
        }
    }

    // Base 2: 1 -> 0.1b = 1/2, 2 -> 0.01b = 1/4, 3 -> 0.11b = 3/4, 4 -> 1/8.
    // Base 3: 1 -> 1/3, 2 -> 2/3, 3 -> 0.01 (base 3) = 1/9, 4 -> 4/9.
    #[test]
    fn radical_inverse_mirrors_the_digits() {
        for (i, expect) in [(1, 0.5), (2, 0.25), (3, 0.75), (4, 0.125), (8, 0.0625)] {
            assert!((radical_inverse(i, 2) - expect).abs() < 1e-15);
        }
        for (i, expect) in [
            (1, 1.0 / 3.0),
            (2, 2.0 / 3.0),
            (3, 1.0 / 9.0),
            (4, 4.0 / 9.0),
        ] {
            assert!((radical_inverse(i, 3) - expect).abs() < 1e-15);
        }
        assert_eq!(radical_inverse(0, 2), 0.0);
    }

    #[test]
    fn jitter_is_centred_and_repeats_with_its_period() {
        // Frame 0 uses Halton pair 1: (1/2, 1/3) minus one half each.
        let first = jitter_offset(0, 8);
        assert!((first[0] - 0.0).abs() < 1e-15 && (first[1] + 1.0 / 6.0).abs() < 1e-15);
        assert_eq!(jitter_offset(8, 8), first);
        assert_eq!(jitter_offset(19, 8), jitter_offset(3, 8));
        let mut seen = std::collections::BTreeSet::new();
        for t in 0..8 {
            let o = jitter_offset(t, 8);
            assert!(o.iter().all(|v| (-0.5..0.5).contains(v)));
            seen.insert((o[0].to_bits(), o[1].to_bits()));
        }
        assert_eq!(seen.len(), 8, "eight frames, eight different positions");
    }

    #[test]
    fn hammersley_fills_the_pixel_evenly() {
        let points = hammersley(64);
        assert_eq!(points.len(), 64);
        assert!(points
            .iter()
            .all(|p| p.iter().all(|v| (-0.5..0.5).contains(v))));
        // 64 points on a 4 x 4 grid of cells: a (0, m, 2) net puts exactly 4 in each.
        let mut cells = [0u32; 16];
        for p in &points {
            cells[((p[1] + 0.5) * 4.0) as usize * 4 + ((p[0] + 0.5) * 4.0) as usize] += 1;
        }
        assert!(cells.iter().all(|&c| c == 4), "{cells:?}");
    }

    // A reference pixel must average around its own centre, or every reference
    // frame sits a fraction of a pixel away from its ground truth. One sample
    // is the centre itself.
    #[test]
    fn hammersley_is_centred_on_the_pixel() {
        assert_eq!(hammersley(1), vec![[0.0, 0.0]]);
        for n in [2, 3, 4, 16, 64, 256] {
            let points = hammersley(n);
            for axis in 0..2 {
                let mean = points.iter().map(|p| p[axis]).sum::<f64>() / n as f64;
                assert!(mean.abs() < 1e-15, "n {n}, axis {axis}: mean {mean}");
            }
        }
    }

    // The centres of several pixels lie exactly on this circle (6, 8, 10), where the
    // disk's own shape test flips with rounding as it turns. A disk that turns about
    // its centre never uncovers or loses one of its own points.
    #[test]
    fn a_spinning_disk_keeps_every_point_it_shows() {
        for spin in [7.0, 13.0, 29.0] {
            let scene = Scene {
                width: 64,
                height: 48,
                layers: vec![
                    Layer {
                        shape: Shape::Plane,
                        texture: flat(0.25),
                        motion: Motion::default(),
                    },
                    Layer {
                        shape: Shape::Disk { radius: 10.0 },
                        texture: flat(1.0),
                        motion: Motion {
                            center: [20.5, 20.5],
                            spin,
                            ..Motion::default()
                        },
                    },
                ],
            };
            let prepared = scene.prepare(8).unwrap();
            for t in 1..8 {
                let truth = frame_truth(&prepared, t, 64, 48);
                for i in (0..64 * 48).filter(|&i| truth.layer[i] == 1) {
                    let at = format!("spin {spin}, frame {t}, pixel {}, {}", i % 64, i / 64);
                    assert_eq!(truth.status[i], status::VALID, "{at}");
                    assert_eq!(u32::from(truth.age[i]), t, "{at}");
                }
            }
        }
    }

    // The placement here has no round numbers, so going to local coordinates
    // and back does not return the pixel centre bit for bit.
    #[test]
    fn a_layer_that_does_not_move_has_vectors_of_exactly_zero() {
        let scene = Scene {
            width: 40,
            height: 30,
            layers: vec![Layer {
                shape: Shape::Plane,
                texture: flat(0.5),
                motion: Motion {
                    center: [10.3, 7.7],
                    angle: 33.0,
                    scale: 1.7,
                    ..Motion::default()
                },
            }],
        };
        let prepared = scene.prepare(4).unwrap();
        for (w, h) in [(40, 30), (20, 15)] {
            for t in 1..4 {
                let truth = frame_truth(&prepared, t, w, h);
                assert!(truth.flow.data.iter().all(|&v| v == 0.0), "{w}x{h}, t {t}");
                assert!(truth.status.iter().all(|&s| s == status::VALID));
                assert!(truth.age.iter().all(|&a| u32::from(a) == t));
            }
        }
    }

    #[test]
    fn point_sampling_reads_the_scene_at_shifted_centres() {
        let scene = Scene {
            width: 8,
            height: 2,
            layers: vec![Layer {
                shape: Shape::Plane,
                texture: Texture::Checker {
                    period: 1.0,
                    a: Color([0.0; 3]),
                    b: Color([1.0; 3]),
                },
                motion: Motion::default(),
            }],
        };
        let prepared = scene.prepare(1).unwrap();
        // Full size, no offset: pixel (x, y) is cell x + y.
        let full = render_point(&prepared, 0, 8, 2, [0.0, 0.0]);
        assert_eq!(full.get(0, 0, 0), 0.0);
        assert_eq!(full.get(1, 0, 0), 1.0);
        assert_eq!(full.get(1, 1, 1), 0.0);
        // Half width: output pixel x samples scene x = 2 x + 1 + 2 offset. With
        // offset -0.25 that is 2 x + 0.5 (even cell, dark); with +0.25, 2 x + 1.5 (odd cell, bright).
        let left = render_point(&prepared, 0, 4, 2, [-0.25, 0.0]);
        let right = render_point(&prepared, 0, 4, 2, [0.25, 0.0]);
        for x in 0..4 {
            assert_eq!(left.get(x, 0, 0), 0.0);
            assert_eq!(right.get(x, 0, 0), 1.0);
        }
    }

    // A vertical edge at scene x = 10.25: pixel 10 is one quarter dark side and
    // three quarters bright side. The Hammersley x offsets are evenly spaced, so
    // with 64 samples exactly 16 fall on the dark side.
    #[test]
    fn reference_averages_the_pixel_area() {
        let scene = Scene {
            width: 32,
            height: 4,
            layers: vec![
                Layer {
                    shape: Shape::Plane,
                    texture: flat(0.2),
                    motion: Motion::default(),
                },
                Layer {
                    shape: Shape::Rect {
                        half_width: 100.0,
                        half_height: 100.0,
                    },
                    texture: flat(1.0),
                    motion: Motion {
                        center: [110.25, 0.0],
                        ..Motion::default()
                    },
                },
            ],
        };
        let prepared = scene.prepare(1).unwrap();
        let reference = render_reference(&prepared, 0, 32, 4, 64);
        assert!((reference.image.get(9, 1, 0) - 0.2).abs() < 1e-6);
        assert!((reference.image.get(11, 1, 0) - 1.0).abs() < 1e-6);
        assert!((reference.image.get(10, 1, 0) - (0.25 * 0.2 + 0.75 * 1.0)).abs() < 1e-6);
        assert_eq!(reference.edge[32 + 10], 1);
        assert_eq!(reference.edge[32 + 9], 0);
        assert_eq!(reference.edge[32 + 11], 0);
    }

    #[test]
    fn first_frame_has_layers_but_no_history() {
        let scene = disk_scene(3.0);
        let truth = frame_truth(&scene.prepare(4).unwrap(), 0, 64, 48);
        assert!(truth.status.iter().all(|&s| s == status::FIRST_FRAME));
        assert_eq!(truth.layer[24 * 64 + 20], 1);
        assert_eq!(truth.layer[0], 0);
    }

    #[test]
    fn a_moving_disk_gives_the_expected_vectors_and_uncovered_strip() {
        let scene = disk_scene(3.0);
        let prepared = scene.prepare(6).unwrap();
        let t = 2;
        let truth = frame_truth(&prepared, t, 64, 48);
        let in_disk = |x: usize, y: usize, frame: u32| {
            let cx = 20.0 + 3.0 * f64::from(frame);
            (x as f64 + 0.5 - cx).powi(2) + (y as f64 + 0.5 - 24.0).powi(2) < 100.0
        };
        let mut uncovered = 0;
        for y in 0..48 {
            for x in 0..64 {
                let i = y * 64 + x;
                if in_disk(x, y, t) {
                    // The disk came from 3 pixels to the left and has always been visible.
                    assert_eq!(truth.flow.get(x, y), (-3.0, 0.0));
                    assert_eq!(truth.status[i], status::VALID);
                    assert_eq!(truth.age[i], 2);
                    assert_eq!(truth.layer[i], 1);
                } else {
                    assert_eq!(truth.flow.get(x, y), (0.0, 0.0));
                    assert_eq!(truth.layer[i], 0);
                    let was_covered = in_disk(x, y, t - 1);
                    assert_eq!(
                        truth.status[i],
                        if was_covered {
                            status::DISOCCLUDED
                        } else {
                            status::VALID
                        }
                    );
                    // Age counts back to the last frame the disk sat on this pixel.
                    let expect_age = if was_covered {
                        0
                    } else if in_disk(x, y, 0) {
                        1
                    } else {
                        2
                    };
                    assert_eq!(truth.age[i], expect_age, "pixel ({x}, {y})");
                    uncovered += u32::from(was_covered);
                }
            }
        }
        // A strip v wide along the disk's height 2 r: about 2 * 10 * 3 = 60 pixels.
        assert!(
            (50..=70).contains(&uncovered),
            "{uncovered} pixels uncovered"
        );
    }

    #[test]
    fn a_panning_background_marks_what_enters_the_frame() {
        let scene = Scene {
            width: 32,
            height: 8,
            layers: vec![Layer {
                shape: Shape::Plane,
                texture: flat(0.5),
                motion: Motion {
                    velocity: [-2.0, 0.0],
                    ..Motion::default()
                },
            }],
        };
        let truth = frame_truth(&scene.prepare(4).unwrap(), 1, 32, 8);
        // The plane moves left by 2, so every point was 2 pixels to the right a
        // frame ago, and the right-hand 2 columns were outside the frame.
        for x in 0..32 {
            assert_eq!(truth.flow.get(x, 3), (2.0, 0.0));
            let expect = if x >= 30 {
                status::ENTERED
            } else {
                status::VALID
            };
            assert_eq!(truth.status[3 * 32 + x], expect, "column {x}");
            assert_eq!(truth.age[3 * 32 + x], u8::from(x < 30));
        }
    }

    #[test]
    fn vectors_scale_with_the_output_grid() {
        let scene = disk_scene(3.0);
        let prepared = scene.prepare(4).unwrap();
        let half = frame_truth(&prepared, 1, 32, 24);
        // Output pixel (11, 12) has its centre at scene (23, 25): on the disk.
        assert_eq!(half.layer[12 * 32 + 11], 1);
        assert_eq!(half.flow.get(11, 12), (-1.5, 0.0));
    }

    // A quarter turn per frame about (16, 16): the point seen at centre + (0, 8)
    // in frame 1 was at centre + (8, 0) in frame 0, so its vector is (8, -8).
    #[test]
    fn rotation_gives_curved_motion_vectors() {
        let scene = Scene {
            width: 32,
            height: 32,
            layers: vec![Layer {
                shape: Shape::Plane,
                texture: flat(0.5),
                motion: Motion {
                    center: [16.0, 16.0],
                    spin: 90.0,
                    ..Motion::default()
                },
            }],
        };
        let truth = frame_truth(&scene.prepare(2).unwrap(), 1, 32, 32);
        // Pixel (15, 23) has its centre at (15.5, 23.5) = centre + (-0.5, 7.5);
        // a quarter turn back gives centre + (7.5, 0.5), a move of (8, -7).
        let (dx, dy) = truth.flow.get(15, 23);
        assert!(
            (dx - 8.0).abs() < 1e-5 && (dy + 7.0).abs() < 1e-5,
            "({dx}, {dy})"
        );
    }
}
