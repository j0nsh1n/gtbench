//! The letters of the shape `text` (SPEC.md section 4.6): our own, drawn with a
//! round pen, so that motion and occlusion are as exact as for a disk.

use crate::bail;
use crate::error::Result;
use std::sync::LazyLock;

/// The most characters of one text, spaces and line ends included.
const MAX_CHARS: usize = 1000;

/// The table of SPEC 4.6, to be read beside it: `x` then `y` of each corner in
/// units, `y` downwards, `/` between strokes. A stroke of one point is a dot.
const TABLE: [(u8, &str); 44] = [
    (b'A', "06 02 20 42 46 / 04 44"),
    (b'B', "03 33 42 41 30 00 06 36 45 44 33"),
    (b'C', "41 30 10 01 05 16 36 45"),
    (b'D', "00 20 42 44 26 06 00"),
    (b'E', "40 00 06 46 / 03 33"),
    (b'F', "40 00 06 / 03 33"),
    (b'G', "41 30 10 01 05 16 36 45 43 23"),
    (b'H', "00 06 / 40 46 / 03 43"),
    (b'I', "10 30 / 20 26 / 16 36"),
    (b'J', "40 45 36 16 05"),
    (b'K', "00 06 / 40 03 46"),
    (b'L', "00 06 46"),
    (b'M', "06 00 23 40 46"),
    (b'N', "06 00 46 40"),
    (b'O', "10 30 41 45 36 16 05 01 10"),
    (b'P', "06 00 30 41 42 33 03"),
    (b'Q', "10 30 41 45 36 16 05 01 10 / 24 46"),
    (b'R', "06 00 30 41 42 33 03 / 23 46"),
    (b'S', "41 30 10 01 02 13 33 44 45 36 16 05"),
    (b'T', "00 40 / 20 26"),
    (b'U', "00 05 16 36 45 40"),
    (b'V', "00 26 40"),
    (b'W', "00 16 22 36 40"),
    (b'X', "00 46 / 40 06"),
    (b'Y', "00 23 40 / 23 26"),
    (b'Z', "00 40 06 46"),
    (b'0', "10 30 41 45 36 16 05 01 10 / 32 14"),
    (b'1', "11 20 26 / 16 36"),
    (b'2', "01 10 30 41 42 06 46"),
    (b'3', "01 10 30 41 42 33 44 45 36 16 05 / 13 33"),
    (b'4', "36 30 04 44"),
    (b'5', "40 00 03 33 44 45 36 16 05"),
    (b'6', "41 30 10 01 05 16 36 45 44 33 03"),
    (b'7', "00 40 16"),
    (b'8', "13 02 01 10 30 41 42 33 44 45 36 16 05 04 13 33"),
    (b'9', "05 16 36 45 41 30 10 01 02 13 43"),
    (b'.', "26"),
    (b'!', "20 24 / 26"),
    (b',', "26 17"),
    (b':', "22 / 25"),
    (b'-', "13 33"),
    (b'+', "21 25 / 03 43"),
    (b'/', "40 06"),
    (b'?', "01 10 30 41 42 23 24 / 26"),
];

type Point = [f64; 2];

/// The strokes of every ASCII character as straight pieces; a dot is a piece of
/// no length. Empty for a character without a drawing.
static GLYPHS: LazyLock<[Vec<[Point; 2]>; 128]> = LazyLock::new(|| {
    let mut glyphs: [Vec<[Point; 2]>; 128] = std::array::from_fn(|_| Vec::new());
    for (character, strokes) in TABLE {
        let pieces = &mut glyphs[usize::from(character)];
        for stroke in strokes.split('/') {
            let corners: Vec<Point> = stroke
                .split_whitespace()
                .map(|corner| {
                    let digit = |i: usize| f64::from(corner.as_bytes()[i] - b'0');
                    [digit(0), digit(1)]
                })
                .collect();
            if let [dot] = corners[..] {
                pieces.push([dot, dot]);
            }
            pieces.extend(corners.windows(2).map(|w| [w[0], w[1]]));
        }
    }
    glyphs
});

fn glyph(character: char) -> &'static [[Point; 2]] {
    GLYPHS.get(character as usize).map_or(&[], Vec::as_slice)
}

fn distance_squared(p: Point, [a, b]: [Point; 2]) -> f64 {
    let d = [b[0] - a[0], b[1] - a[1]];
    let v = [p[0] - a[0], p[1] - a[1]];
    let length_squared = d[0] * d[0] + d[1] * d[1];
    let t = if length_squared > 0.0 {
        ((v[0] * d[0] + v[1] * d[1]) / length_squared).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let e = [v[0] - t * d[0], v[1] - t * d[1]];
    e[0] * e[0] + e[1] * e[1]
}

/// A text laid out once, so that a sample looks at one letter and not at the whole text.
/// `text`, `size` and `stroke` must have passed [`check`].
pub(crate) struct Block<'a> {
    lines: Vec<&'a [u8]>,
    /// Pixels in one unit of the table.
    unit: f64,
    /// From the origin, the centre of the block, to its top left corner, in units.
    corner: Point,
    radius_squared: f64,
}

impl<'a> Block<'a> {
    pub(crate) fn new(text: &'a str, size: f64, stroke: f64) -> Block<'a> {
        // Every character that passes `check` is one byte.
        let lines: Vec<&[u8]> = text.split('\n').map(str::as_bytes).collect();
        let longest = lines.iter().map(|l| l.len()).max().unwrap_or(0);
        let unit = size / 6.0;
        let radius = stroke / 2.0 / unit;
        Block {
            corner: [3.0 * longest as f64 - 1.0, 5.0 * lines.len() as f64 - 2.0],
            lines,
            unit,
            radius_squared: radius * radius,
        }
    }

    /// Whether local point `u` lies within the pen of a stroke.
    pub(crate) fn contains(&self, u: Point) -> bool {
        let x = u[0] / self.unit + self.corner[0];
        let y = u[1] / self.unit + self.corner[1];
        // The pen reaches at most one unit, so only the letter of this cell can be near.
        let column = ((x + 1.0) / 6.0).floor();
        let line = ((y + 1.0) / 10.0).floor();
        if column < 0.0 || line < 0.0 {
            return false;
        }
        let letters = self.lines.get(line as usize);
        let Some(&character) = letters.and_then(|l| l.get(column as usize)) else {
            return false;
        };
        let p = [x - 6.0 * column, y - 10.0 * line];
        glyph(char::from(character))
            .iter()
            .any(|&piece| distance_squared(p, piece) < self.radius_squared)
    }
}

/// Fails, naming the field, when a text shape breaks a limit of SPEC 4.6.
pub(crate) fn check(text: &str, size: f64, stroke: f64) -> Result<()> {
    if !(size.is_finite() && size > 0.0) {
        bail!("text size must be positive, got {size}");
    }
    if !(stroke > 0.0 && stroke <= size / 3.0) {
        bail!("text stroke must be above 0 and at most size / 3, got {stroke}");
    }
    let count = text.chars().count();
    if !(1..=MAX_CHARS).contains(&count) {
        bail!("text must have 1 to {MAX_CHARS} characters, got {count}");
    }
    let blank = |c: char| c == ' ' || c == '\n';
    if let Some(c) = text.chars().find(|&c| !blank(c) && glyph(c).is_empty()) {
        bail!("text holds {c:?}, which has no letter");
    }
    if text.chars().all(blank) {
        bail!("text must have at least one drawn character, got {text:?}");
    }
    Ok(())
}
