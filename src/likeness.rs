//! How alike two pictures are in their detail (SPEC.md section 8.1, rule 5). Pure functions, no files.

use crate::filter::{convolve_separable, gaussian_taps};
use crate::image::{Image, Transfer};
use crate::kernel::Kernel;
use crate::resample::{resize, Boundary};

/// Pixels of the longer side of the small copy.
const LONG_SIDE: usize = 64;
/// The blur that is taken away, so that only detail is left.
const BLUR_SIGMA: f64 = 2.0;
/// From this score on two pictures are taken to show the same scene.
const SIMILAR_SCORE: f64 = 0.7;
/// Below this mean square a picture has too little detail to compare.
const MIN_MEAN_ENERGY: f64 = 1e-5;
/// A shift counts only while it keeps this share of the detail of each picture.
const MIN_SHARE: f64 = 0.7;
/// More than rounding can put between a table sum and a direct one, as a share of the energy.
const TABLE_SLACK: f64 = 1e-9;

/// The detail of a picture's small copy, row by row.
#[derive(Clone, Debug, PartialEq)]
pub struct Detail {
    width: usize,
    height: usize,
    values: Vec<f64>,
    energy: f64,
}

impl Detail {
    /// `None` when there is too little detail to compare. The picture must have pixels.
    pub fn of(picture: &Image) -> Option<Detail> {
        let (width, height) = small_size(picture.width, picture.height);
        let luma = picture.to_transfer(Transfer::Srgb).luma();
        let copy = resize(
            &luma,
            &Kernel::Triangle,
            width,
            height,
            true,
            0.0,
            0.0,
            Boundary::Clamp,
        );
        let blurred = convolve_separable(&copy, &gaussian_taps(BLUR_SIGMA), Boundary::Reflect);
        let values = copy
            .data
            .iter()
            .zip(&blurred.data)
            .map(|(&c, &b)| f64::from(c) - f64::from(b))
            .collect();
        Detail::from_values(width, height, values)
    }

    fn from_values(width: usize, height: usize, values: Vec<f64>) -> Option<Detail> {
        let energy = values.iter().map(|v| v * v).sum();
        has_detail(energy, values.len()).then_some(Detail {
            width,
            height,
            values,
            energy,
        })
    }
}

impl Detail {
    /// This detail, mirrored and turned by quarter turns: the eight ways training data is often multiplied.
    pub fn every_way(&self) -> Vec<Detail> {
        let mut ways = Vec::with_capacity(8);
        for swap in [false, true] {
            let (width, height) = if swap {
                (self.height, self.width)
            } else {
                (self.width, self.height)
            };
            for (flip_x, flip_y) in [(false, false), (true, false), (false, true), (true, true)] {
                let mut values = Vec::with_capacity(self.values.len());
                for y in 0..height {
                    for x in 0..width {
                        let x = if flip_x { width - 1 - x } else { x };
                        let y = if flip_y { height - 1 - y } else { y };
                        let (x, y) = if swap { (y, x) } else { (x, y) };
                        values.push(self.values[y * self.width + x]);
                    }
                }
                ways.push(Detail {
                    width,
                    height,
                    values,
                    energy: self.energy,
                });
            }
        }
        ways
    }
}

/// Whether a score of [`likeness`] refuses.
pub(crate) fn too_alike(score: f64) -> bool {
    score >= SIMILAR_SCORE
}

fn has_detail(energy: f64, pixels: usize) -> bool {
    energy / pixels as f64 >= MIN_MEAN_ENERGY
}

/// The longer side becomes [`LONG_SIDE`], the other is rounded, halves up.
fn small_size(width: usize, height: usize) -> (usize, usize) {
    let (long, short) = (width.max(height), width.min(height));
    let other = ((2 * LONG_SIDE * short + long) / (2 * long)).max(1);
    if width >= height {
        (LONG_SIDE, other)
    } else {
        (other, LONG_SIDE)
    }
}

/// Running sums of the squares, so that the energy of any rectangle costs four reads.
struct Table {
    stride: usize,
    sums: Vec<f64>,
}

impl Table {
    fn new(d: &Detail) -> Table {
        let stride = d.width + 1;
        let mut sums = vec![0.0; stride * (d.height + 1)];
        for y in 0..d.height {
            let mut row = 0.0;
            for x in 0..d.width {
                row += d.values[y * d.width + x].powi(2);
                sums[(y + 1) * stride + x + 1] = sums[y * stride + x + 1] + row;
            }
        }
        Table { stride, sums }
    }

    /// The sum over `x0..x1` by `y0..y1`.
    fn rect(&self, (x0, x1): (usize, usize), (y0, y1): (usize, usize)) -> f64 {
        let at = |x: usize, y: usize| self.sums[y * self.stride + x];
        at(x1, y1) - at(x0, y1) - at(x1, y0) + at(x0, y0)
    }
}

/// The indices of `b` whose partner `j + shift` exists in `a`, as a half-open range.
fn overlap(a: usize, b: usize, shift: isize) -> (usize, usize) {
    let first = (-shift).max(0) as usize;
    let end = (a as isize - shift).min(b as isize).max(0) as usize;
    (first, end)
}

/// The best absolute correlation over all shifts by whole pixels that keep enough of both
/// pictures' detail; 0 when no shift does.
pub fn likeness(a: &Detail, b: &Detail) -> f64 {
    let (table_a, table_b) = (Table::new(a), Table::new(b));
    let need_a = MIN_SHARE * a.energy;
    let need_b = MIN_SHARE * b.energy;
    let mut best = 0.0f64;
    for dy in 1 - b.height as isize..a.height as isize {
        let rows = overlap(a.height, b.height, dy);
        for dx in 1 - b.width as isize..a.width as isize {
            let cols = overlap(a.width, b.width, dx);
            let moved = |(first, end): (usize, usize), shift: isize| {
                (
                    first.wrapping_add_signed(shift),
                    end.wrapping_add_signed(shift),
                )
            };
            // Only skips what cannot count; the direct sums below decide.
            if table_a.rect(moved(cols, dx), moved(rows, dy)) < need_a - TABLE_SLACK * a.energy
                || table_b.rect(cols, rows) < need_b - TABLE_SLACK * b.energy
            {
                continue;
            }
            let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
            for y in rows.0..rows.1 {
                let row_a = y.wrapping_add_signed(dy) * a.width;
                let row_b = y * b.width;
                for x in cols.0..cols.1 {
                    let va = a.values[row_a + x.wrapping_add_signed(dx)];
                    let vb = b.values[row_b + x];
                    ab += va * vb;
                    aa += va * va;
                    bb += vb * vb;
                }
            }
            if aa >= need_a && bb >= need_b {
                best = best.max(ab.abs() / (aa * bb).sqrt());
            }
        }
    }
    best
}

// Hand-made grids, one row high unless said. The shift `s` pairs `a[j + s]` with `b[j]`.
#[cfg(test)]
mod tests {
    use super::*;

    fn row(values: &[f64]) -> Detail {
        Detail::from_values(values.len(), 1, values.to_vec()).expect("enough detail")
    }

    #[track_caller]
    fn scores(a: &[f64], b: &[f64], expected: f64) {
        let found = likeness(&row(a), &row(b));
        assert!((found - expected).abs() < 1e-12, "{found}, not {expected}");
    }

    #[test]
    fn the_same_detail_and_its_negative_score_one() {
        let a = [1.0, -1.0, 0.0, 0.0];
        scores(&a, &a, 1.0);
        scores(&a, &[-1.0, 1.0, 0.0, 0.0], 1.0);
    }

    // Shift 0 has 1 / 2, shift 1 has 2 / 2.
    #[test]
    fn a_shifted_copy_scores_one() {
        scores(&[0.0, 1.0, -1.0, 0.0], &[1.0, -1.0, 0.0, 0.0], 1.0);
    }

    // Three of four items must overlap: shifts -1, 0, 1 with sums 1, 0, 1 over 3.
    #[test]
    fn unrelated_detail_scores_low() {
        scores(&[1.0, -1.0, 1.0, -1.0], &[1.0, 1.0, -1.0, -1.0], 1.0 / 3.0);
    }

    // Shift 0 has 7 / sqrt(10 * 10); shift -1 keeps only 6 of 10 of b and does not count.
    #[test]
    fn the_limit_itself_is_reached_exactly() {
        let a = row(&[3.0, 1.0, 0.0, 0.0]);
        let at = likeness(&a, &row(&[2.0, 1.0, 2.0, 1.0]));
        assert_eq!(at, 0.7);
        assert!(too_alike(at));
        let below = likeness(&a, &row(&[2.0, 1.0, 2.0, 2.0]));
        assert!((below - 7.0 / 130f64.sqrt()).abs() < 1e-12, "{below}");
        assert!(!too_alike(below));
    }

    #[test]
    fn a_shift_that_loses_detail_does_not_count() {
        scores(&[1.0, 1.0, 0.0, 0.0], &[1.0, 0.0, 1.0, 0.0], 0.5);
    }

    // b[i] = a[i + 3] for i < 7; that overlap holds exactly 7 of 10.
    #[test]
    fn a_shift_with_exactly_the_share_counts() {
        scores(
            &[1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0, -1.0, 1.0],
            &[-1.0, 1.0, 1.0, 1.0, 1.0, -1.0, 1.0, -1.0, -1.0, -1.0],
            1.0,
        );
    }

    #[test]
    fn shifts_are_not_capped() {
        let at = |from: usize| {
            let mut v = vec![0.0; 64];
            v[from..from + 4].copy_from_slice(&[1.0, -1.0, -1.0, 1.0]);
            v
        };
        scores(&at(44), &at(4), 1.0);
    }

    #[test]
    fn two_rows_are_shifted_in_both_directions() {
        let at = |x: usize, y: usize| {
            let mut v = vec![0.0; 16];
            v[y * 4 + x] = 1.0;
            v[y * 4 + x + 1] = -1.0;
            Detail::from_values(4, 4, v).unwrap()
        };
        assert_eq!(likeness(&at(2, 3), &at(0, 0)), 1.0);
        assert_eq!(likeness(&at(0, 0), &at(2, 3)), 1.0);
    }

    // Read off a 3 x 2 grid by hand.
    #[test]
    fn a_detail_has_eight_ways() {
        let grid = Detail::from_values(3, 2, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let ways: Vec<_> = grid
            .every_way()
            .into_iter()
            .map(|d| (d.width, d.height, d.values))
            .collect();
        let expected = [
            (3, 2, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            (3, 2, vec![3.0, 2.0, 1.0, 6.0, 5.0, 4.0]),
            (3, 2, vec![4.0, 5.0, 6.0, 1.0, 2.0, 3.0]),
            (3, 2, vec![6.0, 5.0, 4.0, 3.0, 2.0, 1.0]),
            (2, 3, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]),
            (2, 3, vec![4.0, 1.0, 5.0, 2.0, 6.0, 3.0]),
            (2, 3, vec![3.0, 6.0, 2.0, 5.0, 1.0, 4.0]),
            (2, 3, vec![6.0, 3.0, 5.0, 2.0, 4.0, 1.0]),
        ];
        assert_eq!(ways, expected);
    }

    #[test]
    fn the_floor_is_a_mean_square_of_a_hundred_thousandth() {
        assert!(has_detail(4e-5, 4));
        assert!(!has_detail(4e-5f64.next_down(), 4));
        assert_eq!(Detail::from_values(4, 1, vec![0.0; 4]), None);
    }

    #[test]
    fn the_small_copy_keeps_the_shape() {
        for (size, small) in [
            ((240, 144), (64, 38)),
            ((128, 75), (64, 38)),
            ((200, 100), (64, 32)),
            ((100, 100), (64, 64)),
            ((24, 32), (48, 64)),
            ((32, 24), (64, 48)),
            ((500, 3), (64, 1)),
            ((3, 500), (1, 64)),
            ((1, 1), (64, 64)),
        ] {
            assert_eq!(small_size(size.0, size.1), small, "{size:?}");
        }
    }
}
