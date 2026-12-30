//! M4: how much of each older frame shows through at the same screen position (SPEC.md section 5).

use crate::image::Image;

/// A pivot this far below the largest matrix entry is rounding noise: the
/// old frames then do not differ enough to tell their weights apart.
const SINGULAR: f64 = 1e-12;

/// The least-squares weights `h_1..h_lags` of `d_t ~ sum_k h_k (R_{t-k} - R_t)`, and
/// the separation of the regressors from the same normal matrix. The weights are
/// `None` when the sequence does not determine them; the separation is then 0.
pub(super) fn weights(
    d: &[Image],
    reference: &[Image],
    lags: usize,
    tau: f64,
) -> (Option<Vec<f64>>, f64) {
    // No frame has that many older frames, and nothing may be sized by a count read from a command line.
    if lags >= d.len() {
        return (None, 0.0);
    }
    // One row per lag: the normal matrix, then the right-hand side.
    let mut rows = vec![vec![0.0f64; lags + 1]; lags];
    let mut x = vec![0.0f64; lags];
    for t in lags + 1..d.len() {
        for (i, &error) in d[t].data.iter().enumerate() {
            let now = f64::from(reference[t].data[i]);
            for (k, x_k) in x.iter_mut().enumerate() {
                *x_k = f64::from(reference[t - 1 - k].data[i]) - now;
            }
            if x[0].abs() <= tau {
                continue;
            }
            for (row, x_r) in rows.iter_mut().zip(&x) {
                for (cell, x_c) in row.iter_mut().zip(&x) {
                    *cell += x_r * x_c;
                }
                row[lags] += x_r * f64::from(error);
            }
        }
    }
    let separation = separation(&rows);
    match solve(rows) {
        Some(h) => (Some(h), separation),
        None => (None, 0.0),
    }
}

/// `min_k 1 / (C^-1)_kk` for the correlation matrix `C` of a normal matrix: the
/// smallest share of one regressor that the others cannot explain. Only the first
/// `n` entries of each of the `n` rows are read. 0 when a regressor is all zero or
/// the matrix is singular.
fn separation(matrix: &[Vec<f64>]) -> f64 {
    let n = matrix.len();
    let scale: Vec<f64> = (0..n).map(|i| matrix[i][i].sqrt()).collect();
    if scale.iter().any(|&s| !(s > 0.0 && s.is_finite())) {
        return 0.0;
    }
    let mut least = 1.0f64;
    for k in 0..n {
        // Column k of the inverse, from a unit right-hand side.
        let system: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                let mut row: Vec<f64> = (0..n)
                    .map(|j| matrix[i][j] / (scale[i] * scale[j]))
                    .collect();
                row.push(if i == k { 1.0 } else { 0.0 });
                row
            })
            .collect();
        let Some(column) = solve(system) else {
            return 0.0;
        };
        let share = 1.0 / column[k];
        if !share.is_finite() {
            return 0.0;
        }
        least = least.min(share);
    }
    least.clamp(0.0, 1.0)
}

/// Gaussian elimination with partial pivoting on `n` rows of `n + 1` values, the right-hand side last.
fn solve(mut rows: Vec<Vec<f64>>) -> Option<Vec<f64>> {
    let n = rows.len();
    let largest = rows
        .iter()
        .flat_map(|row| &row[..n])
        .fold(0.0f64, |m, v| m.max(v.abs()));
    for col in 0..n {
        let pivot = (col..n).max_by(|&a, &b| rows[a][col].abs().total_cmp(&rows[b][col].abs()))?;
        rows.swap(col, pivot);
        let (above, below) = rows.split_at_mut(col + 1);
        let pivot_row = &above[col];
        if pivot_row[col].abs() <= SINGULAR * largest {
            return None;
        }
        for row in below {
            let factor = row[col] / pivot_row[col];
            for (cell, p) in row[col..].iter_mut().zip(&pivot_row[col..]) {
                *cell -= factor * p;
            }
        }
    }
    let mut h = vec![0.0; n];
    for r in (0..n).rev() {
        let known: f64 = (r + 1..n).map(|c| rows[r][c] * h[c]).sum();
        h[r] = (rows[r][n] - known) / rows[r][r];
    }
    Some(h)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::Transfer;

    // 2a + b = 5 and a + 3b = 10 have the solution a = 1, b = 3.
    #[test]
    fn solves_a_small_system() {
        let h = solve(vec![vec![2.0, 1.0, 5.0], vec![1.0, 3.0, 10.0]]).unwrap();
        assert!((h[0] - 1.0).abs() < 1e-12 && (h[1] - 3.0).abs() < 1e-12);
    }

    // 0a + b = 3, a + 0b = 2: without a row swap the first pivot is 0.
    #[test]
    fn swaps_rows_when_the_first_pivot_is_zero() {
        let h = solve(vec![vec![0.0, 1.0, 3.0], vec![1.0, 0.0, 2.0]]).unwrap();
        assert_eq!(h, vec![2.0, 3.0]);
    }

    /// The normal matrix `x_i . x_j` of regressors given as rows of samples.
    fn normal(x: &[&[f64]]) -> Vec<Vec<f64>> {
        x.iter()
            .map(|a| {
                x.iter()
                    .map(|b| a.iter().zip(*b).map(|(p, q)| p * q).sum::<f64>())
                    .collect()
            })
            .collect()
    }

    // (1, 0) and (0, 3) are at a right angle: nothing of one is explained by the other.
    #[test]
    fn regressors_at_a_right_angle_are_fully_separated() {
        let s = separation(&normal(&[&[1.0, 0.0], &[0.0, 3.0]]));
        assert!((s - 1.0).abs() < 1e-12, "{s}");
    }

    // (1, 2) and (2, 4) are the same direction: 1 - cos^2 = 0.
    #[test]
    fn exact_multiples_are_not_separated_at_all() {
        assert_eq!(separation(&normal(&[&[1.0, 2.0], &[2.0, 4.0]])), 0.0);
    }

    // (5, 0) and (3, 4) have a cosine of 15 / (5 * 5) = 0.6, so 1 - 0.36 = 0.64.
    // (5, 0) and (6, 8) point the same way, and the length does not matter.
    #[test]
    fn two_regressors_give_one_minus_cosine_squared() {
        for second in [[3.0, 4.0], [6.0, 8.0]] {
            let s = separation(&normal(&[&[5.0, 0.0], &second]));
            assert!((s - 0.64).abs() < 1e-12, "{second:?}: {s}");
        }
    }

    // A regressor of zeros has no direction.
    #[test]
    fn a_regressor_without_variation_gives_zero() {
        assert_eq!(separation(&normal(&[&[1.0, 2.0], &[0.0, 0.0]])), 0.0);
    }

    // Two pictures take turns, and the last one differs from its twin by one step of a
    // 32-bit float. The second regressor is then too small for the fit, not absent.
    #[test]
    fn without_weights_the_separation_is_zero() {
        let picture = |values: [f32; 2]| Image {
            data: values.to_vec(),
            ..Image::new(2, 1, 1, Transfer::Srgb)
        };
        let (a, b) = ([0.5f32, 0.25], [0.25, 0.5]);
        let reference = [a, b, a, b, [a[0].next_up(), a[1]]].map(picture);
        let (h, separation) = weights(&reference, &reference, 2, 0.02);
        assert_eq!((h, separation), (None, 0.0));
    }

    #[test]
    fn a_singular_system_has_no_weights() {
        assert_eq!(solve(vec![vec![1.0, 2.0, 3.0], vec![2.0, 4.0, 6.0]]), None);
        assert_eq!(solve(vec![vec![0.0; 3]; 2]), None);
    }
}
