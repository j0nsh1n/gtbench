//! Scenes made of moving flat layers (SPEC.md sections 4.1 to 4.3).
//!
//! Every placement can be run backwards, so for any screen position the code
//! can say which layer is in front, which point of it, and where that point
//! was in another frame. That is what makes exact motion vectors possible.

use crate::bail;
use crate::error::{Error, Result};
use crate::image::MAX_SIDE;
use crate::kernel::no_fields;
use crate::letters::{self, Block};
use crate::rng::{derive_key, Site, Stream};
use serde::{Deserialize, Serialize};

/// A point or vector in pixels, `[x, y]`.
pub type Vec2 = [f64; 2];

/// A linear-light colour. In a recipe it is three numbers or one number for grey.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(from = "ColorRepr", into = "ColorRepr")]
pub struct Color(pub [f64; 3]);

#[derive(Serialize, Deserialize)]
#[serde(untagged)]
enum ColorRepr {
    Grey(f64),
    Rgb([f64; 3]),
}

impl From<ColorRepr> for Color {
    fn from(repr: ColorRepr) -> Self {
        match repr {
            ColorRepr::Grey(v) => Color([v; 3]),
            ColorRepr::Rgb(rgb) => Color(rgb),
        }
    }
}

impl From<Color> for ColorRepr {
    fn from(color: Color) -> Self {
        let [r, g, b] = color.0;
        if r == g && g == b {
            ColorRepr::Grey(r)
        } else {
            ColorRepr::Rgb(color.0)
        }
    }
}

impl Color {
    /// `self + (other - self) * t`.
    fn mix(self, other: Color, t: f64) -> [f64; 3] {
        [0, 1, 2].map(|c| self.0[c] + (other.0[c] - self.0[c]) * t)
    }
}

/// Where a layer is opaque, in its own coordinates.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Shape {
    #[serde(deserialize_with = "no_fields")]
    Plane,
    Disk {
        radius: f64,
    },
    Rect {
        half_width: f64,
        half_height: f64,
    },
    /// Letters drawn with a round pen (SPEC 4.6).
    Text {
        text: String,
        size: f64,
        stroke: f64,
    },
}

impl Shape {
    pub fn contains(&self, u: Vec2) -> bool {
        match *self {
            Shape::Plane => true,
            Shape::Disk { radius } => u[0] * u[0] + u[1] * u[1] < radius * radius,
            Shape::Rect {
                half_width,
                half_height,
            } => u[0].abs() < half_width && u[1].abs() < half_height,
            Shape::Text {
                ref text,
                size,
                stroke,
            } => Block::new(text, size, stroke).contains(u),
        }
    }

    /// The layout of a text; `None` for every other shape.
    fn block(&self) -> Option<Block<'_>> {
        match *self {
            Shape::Text {
                ref text,
                size,
                stroke,
            } => Some(Block::new(text, size, stroke)),
            _ => None,
        }
    }
}

/// The colour of a layer as a function of its own coordinates. Angles are in degrees.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Texture {
    Flat {
        color: Color,
    },
    Checker {
        period: f64,
        a: Color,
        b: Color,
    },
    Sine {
        period: f64,
        #[serde(default)]
        angle: f64,
        lo: Color,
        hi: Color,
    },
    ZonePlate {
        k: f64,
        lo: Color,
        hi: Color,
    },
    Gradient {
        #[serde(default)]
        angle: f64,
        length: f64,
        from: Color,
        to: Color,
    },
    ValueNoise {
        cell: f64,
        seed: u64,
        lo: Color,
        hi: Color,
    },
    Patches {
        cols: u32,
        rows: u32,
        size: f64,
        lo: Color,
        hi: Color,
    },
}

/// Distance along the direction `angle` (degrees).
fn along(u: Vec2, angle: f64) -> f64 {
    let a = angle.to_radians();
    u[0] * libm::cos(a) + u[1] * libm::sin(a)
}

impl Texture {
    /// The lattice stream of a `value_noise` texture; `None` for every other kind.
    fn lattice(&self) -> Option<Stream> {
        match *self {
            Texture::ValueNoise { seed, .. } => {
                Some(Stream::new(derive_key(seed, "value_noise", 0, "lattice")))
            }
            _ => None,
        }
    }

    /// The colour at local point `u`. `lattice` must come from [`Texture::lattice`].
    fn value(&self, u: Vec2, lattice: Option<&Stream>) -> [f64; 3] {
        match *self {
            Texture::Flat { color } => color.0,
            Texture::Checker { period, a, b } => {
                let cell = (u[0] / period).floor() + (u[1] / period).floor();
                if cell.rem_euclid(2.0) == 0.0 {
                    a.0
                } else {
                    b.0
                }
            }
            Texture::Sine {
                period,
                angle,
                lo,
                hi,
            } => {
                let phase = 2.0 * std::f64::consts::PI * along(u, angle) / period;
                lo.mix(hi, 0.5 + 0.5 * libm::sin(phase))
            }
            Texture::ZonePlate { k, lo, hi } => {
                lo.mix(hi, 0.5 + 0.5 * libm::cos(k * (u[0] * u[0] + u[1] * u[1])))
            }
            Texture::Gradient {
                angle,
                length,
                from,
                to,
            } => from.mix(to, (0.5 + along(u, angle) / length).clamp(0.0, 1.0)),
            Texture::ValueNoise { cell, lo, hi, .. } => {
                let stream = lattice.expect("value_noise needs its lattice stream");
                lo.mix(hi, value_noise(stream, [u[0] / cell, u[1] / cell]))
            }
            Texture::Patches {
                cols,
                rows,
                size,
                lo,
                hi,
            } => {
                let i = (u[0] / size + f64::from(cols) / 2.0).floor();
                let j = (u[1] / size + f64::from(rows) / 2.0).floor();
                let inside = i >= 0.0 && j >= 0.0 && i < f64::from(cols) && j < f64::from(rows);
                let last = f64::from(cols * rows - 1);
                if inside && last > 0.0 {
                    lo.mix(hi, (j * f64::from(cols) + i) / last)
                } else {
                    lo.0
                }
            }
        }
    }

    fn validate(&self, layer: usize) -> Result<()> {
        let positive = |name: &str, v: f64| -> Result<()> {
            if !(v.is_finite() && v > 0.0) {
                bail!("layer {layer}: texture {name} must be positive, got {v}");
            }
            Ok(())
        };
        match *self {
            Texture::Flat { .. } | Texture::ZonePlate { .. } => Ok(()),
            Texture::Checker { period, .. } | Texture::Sine { period, .. } => {
                positive("period", period)
            }
            Texture::Gradient { length, .. } => positive("length", length),
            Texture::ValueNoise { cell, .. } => positive("cell", cell),
            Texture::Patches {
                cols, rows, size, ..
            } => {
                if !(1..=MAX_PATCHES).contains(&cols) || !(1..=MAX_PATCHES).contains(&rows) {
                    bail!(
                        "layer {layer}: patches needs 1 to {MAX_PATCHES} columns and rows, got {cols} x {rows}"
                    );
                }
                positive("size", size)
            }
        }
    }
}

/// The most patches along one axis. At 65536 a side their count no longer fits in 32 bits.
const MAX_PATCHES: u32 = 4096;

/// Smooth random value in (0, 1) at lattice coordinates `q`: the four corner
/// values blended with the weights `f * f * (3 - 2 f)` (SPEC 4.3).
fn value_noise(stream: &Stream, q: Vec2) -> f64 {
    let (ix, iy) = (q[0].floor(), q[1].floor());
    let smooth = |f: f64| f * f * (3.0 - 2.0 * f);
    let (wx, wy) = (smooth(q[0] - ix), smooth(q[1] - iy));
    // A negative lattice index wraps to a large one, which is still its own site.
    let corner = |dx: i64, dy: i64| {
        let site = Site {
            x: (ix as i64).wrapping_add(dx) as u32,
            y: (iy as i64).wrapping_add(dy) as u32,
            frame: 0,
            channel: 0,
        };
        stream.uniform(site, 0)
    };
    let top = corner(0, 0) * (1.0 - wx) + corner(1, 0) * wx;
    let bottom = corner(0, 1) * (1.0 - wx) + corner(1, 1) * wx;
    top * (1.0 - wy) + bottom * wy
}

/// A back-and-forth movement added to the straight path.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sway {
    pub amplitude: Vec2,
    /// Frames per full swing.
    pub period: f64,
    /// Radians.
    #[serde(default)]
    pub phase: f64,
}

fn one() -> f64 {
    1.0
}

/// How a layer is placed in frame `t` (SPEC 4.1). `angle` and `spin` are in degrees.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Motion {
    #[serde(default)]
    pub center: Vec2,
    #[serde(default)]
    pub velocity: Vec2,
    #[serde(default)]
    pub sway: Option<Sway>,
    #[serde(default)]
    pub angle: f64,
    #[serde(default)]
    pub spin: f64,
    #[serde(default = "one")]
    pub scale: f64,
    #[serde(default)]
    pub zoom: f64,
}

impl Default for Motion {
    fn default() -> Self {
        Motion {
            center: [0.0; 2],
            velocity: [0.0; 2],
            sway: None,
            angle: 0.0,
            spin: 0.0,
            scale: 1.0,
            zoom: 0.0,
        }
    }
}

impl Motion {
    fn center_at(&self, t: f64) -> Vec2 {
        let mut c = [
            self.center[0] + self.velocity[0] * t,
            self.center[1] + self.velocity[1] * t,
        ];
        if let Some(sway) = self.sway {
            let s = libm::sin(2.0 * std::f64::consts::PI * t / sway.period + sway.phase);
            c[0] += sway.amplitude[0] * s;
            c[1] += sway.amplitude[1] * s;
        }
        c
    }

    fn scale_at(&self, t: f64) -> f64 {
        self.scale + self.zoom * t
    }

    fn rotation_at(&self, t: f64) -> (f64, f64) {
        let theta = (self.angle + self.spin * t).to_radians();
        (libm::cos(theta), libm::sin(theta))
    }

    /// Screen position of local point `u` in frame `t`: `c + s * Rot(theta) * u`.
    pub fn to_screen(&self, u: Vec2, t: f64) -> Vec2 {
        let (c, s, (cos, sin)) = (self.center_at(t), self.scale_at(t), self.rotation_at(t));
        [
            c[0] + s * (cos * u[0] - sin * u[1]),
            c[1] + s * (sin * u[0] + cos * u[1]),
        ]
    }

    /// Local point shown at screen position `p` in frame `t`: `Rot(-theta) * (p - c) / s`.
    pub fn to_local(&self, p: Vec2, t: f64) -> Vec2 {
        let (c, s, (cos, sin)) = (self.center_at(t), self.scale_at(t), self.rotation_at(t));
        let d = [(p[0] - c[0]) / s, (p[1] - c[1]) / s];
        [cos * d[0] + sin * d[1], -sin * d[0] + cos * d[1]]
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Layer {
    pub shape: Shape,
    pub texture: Texture,
    #[serde(default)]
    pub motion: Motion,
}

/// A scene: a reference size in pixels and layers ordered back to front.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scene {
    pub width: usize,
    pub height: usize,
    pub layers: Vec<Layer>,
}

impl Scene {
    /// Checks the scene for `frames` frames and prepares it for sampling.
    pub fn prepare(&self, frames: u32) -> Result<PreparedScene<'_>> {
        if self.width == 0 || self.height == 0 {
            bail!("a scene needs a width and a height above 0");
        }
        if self.width > MAX_SIDE || self.height > MAX_SIDE {
            bail!(
                "a scene is at most {MAX_SIDE} pixels wide and high, got {} x {}",
                self.width,
                self.height
            );
        }
        if self.layers.is_empty() || self.layers.len() > 255 {
            bail!("a scene needs 1 to 255 layers, got {}", self.layers.len());
        }
        if self.layers[0].shape != Shape::Plane {
            bail!("layer 0 must have the shape \"plane\" so that every pixel shows something");
        }
        for (i, layer) in self.layers.iter().enumerate() {
            layer.texture.validate(i)?;
            match layer.shape {
                Shape::Text {
                    ref text,
                    size,
                    stroke,
                } => letters::check(text, size, stroke)
                    .map_err(|e| Error(format!("layer {i}: {e}")))?,
                Shape::Disk { radius } if !(radius > 0.0) => {
                    bail!("layer {i}: disk radius must be positive, got {radius}")
                }
                Shape::Rect {
                    half_width,
                    half_height,
                } if !(half_width > 0.0 && half_height > 0.0) => {
                    bail!("layer {i}: rect half sizes must be positive")
                }
                _ => {}
            }
            if let Some(sway) = layer.motion.sway {
                if !(sway.period > 0.0) {
                    bail!(
                        "layer {i}: sway period must be positive, got {}",
                        sway.period
                    );
                }
            }
            // Scale is linear in t, so checking both ends covers every frame.
            let last = f64::from(frames.saturating_sub(1));
            let ends = [layer.motion.scale_at(0.0), layer.motion.scale_at(last)];
            if ends.iter().any(|s| !(s.is_finite() && *s > 0.0)) {
                bail!("layer {i}: scale must stay positive over all {frames} frames");
            }
        }
        Ok(PreparedScene {
            scene: self,
            lattices: self.layers.iter().map(|l| l.texture.lattice()).collect(),
            texts: self.layers.iter().map(|l| l.shape.block()).collect(),
        })
    }
}

/// A checked scene ready for sampling.
pub struct PreparedScene<'a> {
    scene: &'a Scene,
    lattices: Vec<Option<Stream>>,
    /// The laid out text of every layer that is one.
    texts: Vec<Option<Block<'a>>>,
}

impl PreparedScene<'_> {
    pub fn scene(&self) -> &Scene {
        self.scene
    }

    /// The layer in front at screen position `p` in frame `t`, and the local point of it shown there.
    pub fn visible(&self, p: Vec2, t: f64) -> (usize, Vec2) {
        for (i, layer) in self.scene.layers.iter().enumerate().rev() {
            let u = layer.motion.to_local(p, t);
            if self.layer_contains(i, u) {
                return (i, u);
            }
        }
        unreachable!("layer 0 is a plane and contains every point")
    }

    /// Whether a layer above `layer` covers screen position `p` in frame `t`.
    pub fn covered_above(&self, layer: usize, p: Vec2, t: f64) -> bool {
        let mut above = self.scene.layers.iter().enumerate().skip(layer + 1);
        above.any(|(i, l)| self.layer_contains(i, l.motion.to_local(p, t)))
    }

    /// Whether layer `i` is opaque at its local point `u`.
    fn layer_contains(&self, i: usize, u: Vec2) -> bool {
        match &self.texts[i] {
            Some(block) => block.contains(u),
            None => self.scene.layers[i].shape.contains(u),
        }
    }

    /// The linear-light colour at screen position `p` in frame `t`, and the layer it belongs to.
    pub fn color(&self, p: Vec2, t: f64) -> ([f64; 3], usize) {
        let (i, u) = self.visible(p, t);
        (
            self.scene.layers[i]
                .texture
                .value(u, self.lattices[i].as_ref()),
            i,
        )
    }

    /// Whether `p` lies inside the frame `[0, width) x [0, height)`.
    pub fn in_frame(&self, p: Vec2) -> bool {
        p[0] >= 0.0
            && p[1] >= 0.0
            && p[0] < self.scene.width as f64
            && p[1] < self.scene.height as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grey(v: f64) -> Color {
        Color([v; 3])
    }

    fn close(a: Vec2, b: Vec2) -> bool {
        (a[0] - b[0]).abs() < 1e-9 && (a[1] - b[1]).abs() < 1e-9
    }

    #[test]
    fn placement_and_its_inverse_agree() {
        let motion = Motion {
            center: [40.0, 30.0],
            velocity: [3.0, -1.0],
            sway: Some(Sway {
                amplitude: [2.0, 0.0],
                period: 8.0,
                phase: 0.3,
            }),
            angle: 20.0,
            spin: 7.0,
            scale: 1.5,
            zoom: 0.05,
        };
        for t in [0.0, 1.0, 5.0] {
            for u in [[0.0, 0.0], [4.0, -2.5], [-7.0, 3.0]] {
                assert!(close(motion.to_local(motion.to_screen(u, t), t), u));
            }
        }
    }

    // A quarter turn per frame: local (10, 0) sits right of the centre at t = 0
    // and below it at t = 1 (y grows downwards).
    #[test]
    fn spin_turns_points_by_the_stated_angle() {
        let motion = Motion {
            center: [50.0, 50.0],
            spin: 90.0,
            ..Motion::default()
        };
        assert!(close(motion.to_screen([10.0, 0.0], 0.0), [60.0, 50.0]));
        assert!(close(motion.to_screen([10.0, 0.0], 1.0), [50.0, 60.0]));
    }

    #[test]
    fn velocity_and_zoom_follow_the_formula() {
        let motion = Motion {
            center: [10.0, 20.0],
            velocity: [3.0, 0.5],
            scale: 2.0,
            zoom: 0.5,
            ..Motion::default()
        };
        // t = 4: centre (22, 22), scale 4, so local (1, 1) lands at (26, 26).
        assert!(close(motion.to_screen([1.0, 1.0], 4.0), [26.0, 26.0]));
    }

    #[test]
    fn shapes_contain_what_the_spec_says() {
        assert!(Shape::Plane.contains([1e9, -1e9]));
        let disk = Shape::Disk { radius: 5.0 };
        assert!(disk.contains([3.0, 3.9]));
        assert!(!disk.contains([3.0, 4.0]));
        let rect = Shape::Rect {
            half_width: 4.0,
            half_height: 2.0,
        };
        assert!(rect.contains([3.9, -1.9]));
        assert!(!rect.contains([4.0, 0.0]));
        assert!(!rect.contains([0.0, 2.0]));
    }

    #[test]
    fn textures_match_their_formulas() {
        let (lo, hi) = (grey(0.2), grey(0.8));
        let checker = Texture::Checker {
            period: 4.0,
            a: lo,
            b: hi,
        };
        assert_eq!(checker.value([1.0, 1.0], None), lo.0);
        assert_eq!(checker.value([5.0, 1.0], None), hi.0);
        assert_eq!(checker.value([5.0, 5.0], None), lo.0);
        // Just left of the origin is cell -1: odd, so the other colour.
        assert_eq!(checker.value([-1.0, 1.0], None), hi.0);

        let sine = Texture::Sine {
            period: 8.0,
            angle: 0.0,
            lo,
            hi,
        };
        // A quarter period in: sin = 1, the bright end. Three quarters: the dark end.
        assert!((sine.value([2.0, 9.0], None)[0] - 0.8).abs() < 1e-12);
        assert!((sine.value([6.0, 9.0], None)[0] - 0.2).abs() < 1e-12);
        let turned = Texture::Sine {
            period: 8.0,
            angle: 90.0,
            lo,
            hi,
        };
        assert!((turned.value([9.0, 2.0], None)[0] - 0.8).abs() < 1e-12);

        let zone = Texture::ZonePlate { k: 0.01, lo, hi };
        assert!((zone.value([0.0, 0.0], None)[0] - 0.8).abs() < 1e-12);
        // cos(k r^2) = -1 where k r^2 = pi.
        let r = (std::f64::consts::PI / 0.01).sqrt();
        assert!((zone.value([r, 0.0], None)[0] - 0.2).abs() < 1e-9);

        let gradient = Texture::Gradient {
            angle: 0.0,
            length: 100.0,
            from: lo,
            to: hi,
        };
        assert!((gradient.value([-50.0, 3.0], None)[0] - 0.2).abs() < 1e-12);
        assert!((gradient.value([0.0, 3.0], None)[0] - 0.5).abs() < 1e-12);
        assert!((gradient.value([500.0, 3.0], None)[0] - 0.8).abs() < 1e-12);
    }

    // 4 columns by 2 rows of 10-pixel squares centred on the origin: patch (i, j)
    // has level lo + (hi - lo) * (4 j + i) / 7.
    #[test]
    fn patches_step_through_their_levels() {
        let patches = Texture::Patches {
            cols: 4,
            rows: 2,
            size: 10.0,
            lo: grey(0.0),
            hi: grey(0.7),
        };
        let level = |x: f64, y: f64| patches.value([x, y], None)[0];
        assert!((level(-15.0, -5.0) - 0.0).abs() < 1e-12);
        assert!((level(-5.0, -5.0) - 0.1).abs() < 1e-12);
        assert!((level(15.0, -5.0) - 0.3).abs() < 1e-12);
        assert!((level(-15.0, 5.0) - 0.4).abs() < 1e-12);
        assert!((level(15.0, 5.0) - 0.7).abs() < 1e-12);
        assert!((level(25.0, 5.0) - 0.0).abs() < 1e-12);
    }

    #[test]
    fn value_noise_is_smooth_bounded_and_repeatable() {
        let texture = Texture::ValueNoise {
            cell: 8.0,
            seed: 11,
            lo: grey(0.0),
            hi: grey(1.0),
        };
        let lattice = texture.lattice();
        let at = |x: f64, y: f64| texture.value([x, y], lattice.as_ref())[0];
        let mut distinct = std::collections::BTreeSet::new();
        for i in -40..40 {
            for j in -40..40 {
                let v = at(f64::from(i) * 0.7, f64::from(j) * 0.7);
                assert!(v > 0.0 && v < 1.0);
                distinct.insert(v.to_bits());
            }
        }
        assert!(distinct.len() > 1000, "the texture must vary");
        // Crossing a lattice line changes the value by a hair, not a jump.
        assert!((at(8.0 - 1e-7, 3.0) - at(8.0 + 1e-7, 3.0)).abs() < 1e-5);
        assert!((at(-1e-7, 3.0) - at(1e-7, 3.0)).abs() < 1e-5);
        assert_eq!(at(3.3, -4.4).to_bits(), at(3.3, -4.4).to_bits());
        let other = Texture::ValueNoise {
            cell: 8.0,
            seed: 12,
            lo: grey(0.0),
            hi: grey(1.0),
        };
        assert_ne!(
            other.value([3.3, -4.4], other.lattice().as_ref())[0],
            at(3.3, -4.4)
        );
    }

    fn disk_scene() -> Scene {
        Scene {
            width: 64,
            height: 48,
            layers: vec![
                Layer {
                    shape: Shape::Plane,
                    texture: Texture::Flat { color: grey(0.25) },
                    motion: Motion::default(),
                },
                Layer {
                    shape: Shape::Disk { radius: 10.0 },
                    texture: Texture::Flat {
                        color: Color([0.9, 0.5, 0.1]),
                    },
                    motion: Motion {
                        center: [20.0, 24.0],
                        velocity: [3.0, 0.0],
                        ..Motion::default()
                    },
                },
            ],
        }
    }

    #[test]
    fn the_front_layer_wins_and_moves() {
        let scene = disk_scene();
        let prepared = scene.prepare(8).unwrap();
        assert_eq!(prepared.color([20.0, 24.0], 0.0), ([0.9, 0.5, 0.1], 1));
        assert_eq!(prepared.color([40.0, 24.0], 0.0), ([0.25; 3], 0));
        // Four frames later the disk centre is at x = 32.
        assert_eq!(prepared.visible([40.0, 24.0], 4.0).0, 1);
        assert_eq!(prepared.visible([20.0, 24.0], 4.0).0, 0);
        assert!(prepared.in_frame([63.9, 47.9]));
        assert!(!prepared.in_frame([64.0, 10.0]));
        assert!(!prepared.in_frame([-0.1, 10.0]));
    }

    #[test]
    fn bad_scenes_are_refused_with_a_reason() {
        let mut scene = disk_scene();
        scene.layers.swap(0, 1);
        assert!(scene.prepare(8).err().unwrap().0.contains("plane"));

        let mut scene = disk_scene();
        scene.layers[1].motion.zoom = -0.2;
        // Scale 1 - 0.2 t reaches 0 at frame 5.
        assert!(scene.prepare(5).is_ok());
        assert!(scene.prepare(6).err().unwrap().0.contains("scale"));

        let mut scene = disk_scene();
        scene.layers[1].shape = Shape::Disk { radius: 0.0 };
        assert!(scene.prepare(1).is_err());
    }

    #[test]
    fn scenes_round_trip_through_json() {
        let scene = disk_scene();
        let json = serde_json::to_string(&scene).unwrap();
        assert_eq!(serde_json::from_str::<Scene>(&json).unwrap(), scene);
        // A grey is written as one number, and one number reads back as grey.
        assert!(json.contains("\"color\":0.25"));
        let short = r#"{"width":8,"height":8,"layers":[{"shape":{"kind":"plane"},
            "texture":{"kind":"checker","period":2,"a":0,"b":[1,0.5,0]}}]}"#;
        let parsed: Scene = serde_json::from_str(short).unwrap();
        assert_eq!(parsed.layers[0].motion, Motion::default());
        let typo = short.replace("\"period\"", "\"perid\"");
        assert!(serde_json::from_str::<Scene>(&typo).is_err());
    }
}
