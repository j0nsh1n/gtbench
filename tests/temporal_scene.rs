//! A small scene with known motion for the temporal tests: a textured
//! background and, in front of it, a textured disk. Reference, motion vectors,
//! status and age all follow from the two offset functions (SPEC.md 4.5).

#![allow(dead_code, reason = "each test program uses a part of this module")]

use gtbench::image::{Image, Transfer};
use gtbench::rng::{Site, Stream};
use gtbench::temporal::{evaluate, Sequence, TemporalOptions, TemporalReport};
use gtbench::truth::{status, Flow, FrameTruth};

pub const WIDTH: usize = 64;
pub const HEIGHT: usize = 48;
/// Pixels of one frame.
pub const PIXELS: f64 = 3072.0;

type Offset = fn(usize) -> (f64, f64);

#[derive(Clone, Copy)]
pub struct Disk {
    pub radius: f64,
    /// Where the centre is in frame `t`.
    pub centre: Offset,
}

pub struct Scene {
    pub frames: usize,
    pub channels: usize,
    /// Where the background's origin is in frame `t`.
    pub background: Offset,
    pub disk: Option<Disk>,
}

pub fn at_rest(_: usize) -> (f64, f64) {
    (0.0, 0.0)
}

/// 12 frames of a background that does not move.
pub fn still() -> Scene {
    Scene {
        frames: 12,
        channels: 1,
        background: at_rest,
        disk: None,
    }
}

/// 12 frames of a disk that crosses a still background by 3 pixels per frame.
pub fn moving_disk() -> Scene {
    Scene {
        disk: Some(Disk {
            radius: 11.0,
            centre: |t| (14.0 + 3.0 * t as f64, 24.0),
        }),
        ..still()
    }
}

impl Scene {
    /// The layer in front at `p` in frame `t`: 1 the disk, 0 the background.
    fn layer(&self, p: (f64, f64), t: usize) -> u8 {
        let inside = self.disk.is_some_and(|disk| {
            let c = (disk.centre)(t);
            (p.0 - c.0).hypot(p.1 - c.1) < disk.radius
        });
        u8::from(inside)
    }

    /// The point at `p` in frame `t`, in coordinates that move with its layer.
    pub fn local(&self, p: (f64, f64), t: usize) -> (u8, (f64, f64)) {
        let layer = self.layer(p, t);
        let o = self.offset(layer, t);
        (layer, (p.0 - o.0, p.1 - o.1))
    }

    fn offset(&self, layer: u8, t: usize) -> (f64, f64) {
        match self.disk {
            Some(disk) if layer == 1 => (disk.centre)(t),
            _ => (self.background)(t),
        }
    }

    /// A picture of frame `t` whose value depends only on the layer and the point on it.
    pub fn paint(&self, t: usize, f: impl Fn(u8, (f64, f64), usize) -> f64) -> Image {
        Image::from_fn(WIDTH, HEIGHT, self.channels, Transfer::Srgb, |x, y, c| {
            let (layer, u) = self.local((x as f64 + 0.5, y as f64 + 0.5), t);
            f(layer, u, c) as f32
        })
    }

    pub fn reference(&self) -> Vec<Image> {
        (0..self.frames)
            .map(|t| {
                self.paint(t, |layer, u, c| match layer {
                    0 => 0.3 + 0.4 * texture(1 + c as u32, u),
                    _ => 0.15 + 0.7 * texture(11 + c as u32, u),
                })
            })
            .collect()
    }

    pub fn truth(&self) -> Vec<FrameTruth> {
        (0..self.frames).map(|t| self.frame_truth(t)).collect()
    }

    fn frame_truth(&self, t: usize) -> FrameTruth {
        let mut truth = FrameTruth {
            flow: Flow::new(WIDTH, HEIGHT),
            status: vec![status::FIRST_FRAME; WIDTH * HEIGHT],
            age: vec![0; WIDTH * HEIGHT],
            layer: vec![0; WIDTH * HEIGHT],
        };
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                let p = (x as f64 + 0.5, y as f64 + 0.5);
                let (layer, u) = self.local(p, t);
                let i = y * WIDTH + x;
                truth.layer[i] = layer;
                if t == 0 {
                    continue;
                }
                let place = |s: usize| {
                    let o = self.offset(layer, s);
                    (u.0 + o.0, u.1 + o.1)
                };
                let inside = |q: (f64, f64)| {
                    q.0 >= 0.0 && q.1 >= 0.0 && q.0 < WIDTH as f64 && q.1 < HEIGHT as f64
                };
                let q = place(t - 1);
                truth.flow.set(x, y, (q.0 - p.0) as f32, (q.1 - p.1) as f32);
                truth.status[i] = if !inside(q) {
                    status::ENTERED
                } else if self.layer(q, t - 1) != layer {
                    status::DISOCCLUDED
                } else {
                    status::VALID
                };
                truth.age[i] = (0..t)
                    .rev()
                    .take_while(|&s| inside(place(s)) && self.layer(place(s), s) == layer)
                    .count() as u8;
            }
        }
        truth
    }
}

/// Random values in (0, 1) on a grid 2 pixels apart, blended linearly between.
/// Points 4 or more pixels apart are independent.
pub fn texture(key: u32, u: (f64, f64)) -> f64 {
    let lattice = Stream::new([key, 0x7e57]);
    let (qx, qy) = (u.0 / 2.0, u.1 / 2.0);
    let (fx, fy) = (qx - qx.floor(), qy - qy.floor());
    let corner = |dx: i64, dy: i64| {
        let site = Site {
            x: (qx.floor() as i64 + dx) as u32,
            y: (qy.floor() as i64 + dy) as u32,
            frame: 0,
            channel: 0,
        };
        lattice.uniform(site, 0)
    };
    (1.0 - fy) * ((1.0 - fx) * corner(0, 0) + fx * corner(1, 0))
        + fy * ((1.0 - fx) * corner(0, 1) + fx * corner(1, 1))
}

pub fn score_with(
    output: &[Image],
    reference: &[Image],
    truth: &[FrameTruth],
    opt: &TemporalOptions,
) -> TemporalReport {
    let seq = Sequence {
        output,
        reference: Some(reference),
        truth,
    };
    evaluate(&seq, opt).unwrap().0
}

pub fn score(output: &[Image], reference: &[Image], truth: &[FrameTruth]) -> TemporalReport {
    score_with(output, reference, truth, &TemporalOptions::default())
}

pub fn within(what: &str, got: f64, want: f64, limit: f64) -> Result<(), String> {
    if (got - want).abs() <= limit {
        Ok(())
    } else {
        Err(format!("{what} {got}, expected {want} +- {limit}"))
    }
}
