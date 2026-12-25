//! Weighted donor draws, nearest-neighbour matching, and predictive mean matching windows.

use ndarray::ArrayView2;
use rayon::prelude::*;

/// Start and end indices of each cell `0..n_cells` in a sorted `donor_cell` slice.
pub(crate) fn cell_bounds(donor_cell: &[usize], n_cells: usize) -> Vec<usize> {
    let mut ends = vec![0usize; n_cells + 1];
    let mut pos = 0usize;
    let m = donor_cell.len();
    for (c, slot) in ends.iter_mut().enumerate().take(n_cells) {
        while pos < m && donor_cell[pos] < c {
            pos += 1;
        }
        *slot = pos;
        while pos < m && donor_cell[pos] == c {
            pos += 1;
        }
    }
    ends[n_cells] = pos;
    ends
}

/// Cumulative non-negative weights and last positive-weight index for `drawn_between`.
pub(crate) struct CumWeights {
    total: Vec<f64>,
    last_pos: Vec<i64>,
}

impl CumWeights {
    pub(crate) fn new(w: &[f64]) -> Self {
        let m = w.len();
        let mut total = Vec::with_capacity(m + 1);
        let mut last_pos = Vec::with_capacity(m + 1);
        total.push(0.0);
        last_pos.push(-1);
        let mut acc = 0.0;
        let mut last = -1i64;
        for (i, &wi) in w.iter().enumerate() {
            if wi > 0.0 {
                acc += wi;
                last = i as i64;
            }
            total.push(acc);
            last_pos.push(last);
        }
        Self { total, last_pos }
    }

    /// Position at share `u` of the weight in `[first, end)`, or `-1` if none has positive weight.
    #[inline]
    pub(crate) fn draw_one(&self, first: usize, end: usize, u: f64) -> i64 {
        let last = self.last_pos[end];
        if last < first as i64 {
            return -1;
        }
        let target = self.total[first] + u * (self.total[end] - self.total[first]);
        // Matches NumPy searchsorted(total[1:], target, side="right"), clamped to [first, last].
        let rel = self.total[first + 1..=end].partition_point(|&v| v <= target);
        ((first + rel).min(last as usize)) as i64
    }
}

/// Position of the donor at share `u` of the weight in `[first[t], end[t])`, or `-1`.
pub(crate) fn drawn_between(w: &[f64], first: &[usize], end: &[usize], u: &[f64]) -> Vec<i64> {
    let cum = CumWeights::new(w);
    first
        .iter()
        .zip(end)
        .zip(u)
        .map(|((&f, &e), &ut)| cum.draw_one(f, e, ut))
        .collect()
}

/// Position of the donor at share `u` of its cell's weight, or `-1` without positive weight.
pub(crate) fn drawn(
    w: &[f64],
    donor_cell: &[usize],
    n_cells: usize,
    u: &[f64],
    taker_cell: &[usize],
) -> Vec<i64> {
    let ends = cell_bounds(donor_cell, n_cells);
    let cum = CumWeights::new(w);
    taker_cell
        .iter()
        .zip(u)
        .map(|(&c, &ut)| cum.draw_one(ends[c], ends[c + 1], ut))
        .collect()
}

/// Order donors by `value` within each sorted cell, and draw each taker's position in that order.
pub(crate) fn ranked_draw(
    value: &[f64],
    w: &[f64],
    donor_cell: &[usize],
    n_cells: usize,
    u: &[f64],
    taker_cell: &[usize],
) -> (Vec<usize>, Vec<i64>) {
    let m = value.len();
    let ends = cell_bounds(donor_cell, n_cells);
    let mut order: Vec<usize> = (0..m).collect();
    for c in 0..n_cells {
        order[ends[c]..ends[c + 1]].sort_by(|&a, &b| value[a].total_cmp(&value[b]));
    }
    let w_ord: Vec<f64> = order.iter().map(|&i| w[i]).collect();
    let cum = CumWeights::new(&w_ord);
    let at = taker_cell
        .iter()
        .zip(u)
        .map(|(&c, &ut)| cum.draw_one(ends[c], ends[c + 1], ut))
        .collect();
    (order, at)
}

/// `[start, end)` of the `k` values closest to `wanted` among sorted `values`, including boundary ties.
#[inline]
pub(crate) fn nearest_window(
    sorted_values: &[f64],
    wanted: f64,
    k: usize,
    max_abs: f64,
) -> (usize, usize) {
    let m = sorted_values.len();
    if m == 0 {
        return (0, 0);
    }
    let k = k.min(m).max(1);
    let mut first = 0usize;
    let mut last = m - k;
    while first < last {
        let mid = first + (last - first) / 2;
        let after = sorted_values[mid + k];
        if wanted - sorted_values[mid] > after - wanted {
            first = mid + 1;
        } else {
            last = mid;
        }
    }
    let mut reach = (wanted - sorted_values[first]).max(sorted_values[first + k - 1] - wanted);
    // Relative tolerance keeps mathematically tied distances independent of rounding.
    reach += 1e-12 * wanted.abs().max(max_abs);
    let lo = wanted - reach;
    let hi = wanted + reach;
    let start = sorted_values.partition_point(|&v| v < lo);
    let end = sorted_values.partition_point(|&v| v <= hi);
    (start, end)
}

/// Match each taker to its `n_donors` closest positive-weight donors on standardized `x` within
/// its cell (including distance ties) and draw one donor proportional to weight using `draw[t]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn nn_match_and_draw(
    x: ArrayView2<'_, f64>,
    donors: &[usize],
    donor_cell: &[usize],
    takers: &[usize],
    taker_cell: &[usize],
    n_cells: usize,
    w: &[f64],
    draw: &[f64],
    n_donors: usize,
) -> Vec<Option<usize>> {
    let n_takers = takers.len();
    let mut out = vec![None; n_takers];
    if n_takers == 0 || donors.is_empty() {
        return out;
    }

    let d_ends = cell_bounds(donor_cell, n_cells);
    let mut takers_by_cell: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_cells];
    for (ti, (&t, &c)) in takers.iter().zip(taker_cell).enumerate() {
        takers_by_cell[c].push((ti, t));
    }

    let p = x.ncols();
    let k_near = n_donors.max(1);

    for (c, t_list) in takers_by_cell.iter().enumerate() {
        if t_list.is_empty() {
            continue;
        }
        let pos_d: Vec<usize> = donors[d_ends[c]..d_ends[c + 1]]
            .iter()
            .copied()
            .filter(|&r| w[r] > 0.0)
            .collect();
        let m = pos_d.len();
        if m == 0 {
            continue;
        }
        let k_eff = k_near.min(m);
        let w_pos: Vec<f64> = pos_d.iter().map(|&r| w[r]).collect();

        // All positive-weight donors in the cell enter the candidate pool.
        if k_eff >= m || p == 0 {
            let cum = CumWeights::new(&w_pos);
            for &(ti, t) in t_list {
                let at = cum.draw_one(0, m, draw[t]);
                if at >= 0 {
                    out[ti] = Some(pos_d[at as usize]);
                }
            }
            continue;
        }

        // Fast O(m log m + t log m) 1D path, centered so tolerance is shift- and scale-invariant.
        if p == 1 {
            let total_w: f64 = w_pos.iter().sum();
            let mean_0: f64 = pos_d
                .iter()
                .zip(&w_pos)
                .map(|(&r, &wi)| (wi / total_w) * x[[r, 0]])
                .sum();
            let mut perm: Vec<usize> = (0..m).collect();
            // Stable sort preserves canonical donor value order on exact x ties.
            perm.sort_by(|&a, &b| x[[pos_d[a], 0]].total_cmp(&x[[pos_d[b], 0]]));
            let x_sorted: Vec<f64> = perm.iter().map(|&i| x[[pos_d[i], 0]] - mean_0).collect();
            let d_sorted: Vec<usize> = perm.iter().map(|&i| pos_d[i]).collect();
            let w_sorted: Vec<f64> = perm.iter().map(|&i| w_pos[i]).collect();
            let max_abs = x_sorted.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
            let cum = CumWeights::new(&w_sorted);
            for &(ti, t) in t_list {
                let (s, e) = nearest_window(&x_sorted, x[[t, 0]] - mean_0, k_eff, max_abs);
                let at = cum.draw_one(s, e, draw[t]);
                if at >= 0 {
                    out[ti] = Some(d_sorted[at as usize]);
                }
            }
            continue;
        }

        // General p >= 2: weighted standardization on positive-weight donors of this cell.
        let total_w: f64 = w_pos.iter().sum();
        let mut mu = vec![0.0; p];
        for (&r, &wi) in pos_d.iter().zip(&w_pos) {
            let sh = wi / total_w;
            for j in 0..p {
                mu[j] += sh * x[[r, j]];
            }
        }
        let mut var = vec![0.0; p];
        let mut max_dev = vec![0.0f64; p];
        for (&r, &wi) in pos_d.iter().zip(&w_pos) {
            let sh = wi / total_w;
            for j in 0..p {
                let d = x[[r, j]] - mu[j];
                var[j] += sh * d * d;
                max_dev[j] = max_dev[j].max(d.abs());
            }
        }
        let inv_sd: Vec<f64> = (0..p)
            .map(|j| {
                if var[j] > 0.0 && max_dev[j] > 0.0 {
                    1.0 / var[j].sqrt()
                } else {
                    0.0
                }
            })
            .collect();

        if inv_sd.iter().all(|&s| s == 0.0) {
            let cum = CumWeights::new(&w_pos);
            for &(ti, t) in t_list {
                let at = cum.draw_one(0, m, draw[t]);
                if at >= 0 {
                    out[ti] = Some(pos_d[at as usize]);
                }
            }
            continue;
        }

        let mut z_d = vec![0.0; m * p];
        for (i, &r) in pos_d.iter().enumerate() {
            let row = &mut z_d[i * p..(i + 1) * p];
            for j in 0..p {
                row[j] = (x[[r, j]] - mu[j]) * inv_sd[j];
            }
        }

        let match_one = |t: usize, z_t: &mut [f64], d2: &mut [f64], scratch: &mut [f64]| -> usize {
            for j in 0..p {
                z_t[j] = (x[[t, j]] - mu[j]) * inv_sd[j];
            }
            for (i, slot) in d2.iter_mut().enumerate().take(m) {
                let row = &z_d[i * p..(i + 1) * p];
                let mut acc = 0.0;
                for j in 0..p {
                    let diff = z_t[j] - row[j];
                    acc += diff * diff;
                }
                *slot = acc;
            }
            scratch.copy_from_slice(d2);
            let (_, nth, _) = scratch.select_nth_unstable_by(k_eff - 1, f64::total_cmp);
            let d_k2 = *nth;
            let reach = d_k2 * (1.0 + 1e-12) + 1e-24;

            let mut sum_w = 0.0;
            let mut last = 0usize;
            for i in 0..m {
                if d2[i] <= reach {
                    sum_w += w_pos[i];
                    last = i;
                }
            }
            let target = draw[t] * sum_w;
            let mut running = 0.0;
            let mut chosen = last;
            for i in 0..m {
                if d2[i] <= reach {
                    running += w_pos[i];
                    if running > target {
                        chosen = i;
                        break;
                    }
                }
            }
            pos_d[chosen]
        };

        if t_list.len() * m >= 16_384 {
            let picked: Vec<(usize, usize)> = t_list
                .par_iter()
                .map_init(
                    || (vec![0.0; p], vec![0.0; m], vec![0.0; m]),
                    |(z_t, d2, scratch), &(ti, t)| (ti, match_one(t, z_t, d2, scratch)),
                )
                .collect();
            for (ti, d) in picked {
                out[ti] = Some(d);
            }
        } else {
            let mut z_t = vec![0.0; p];
            let mut d2 = vec![0.0; m];
            let mut scratch = vec![0.0; m];
            for &(ti, t) in t_list {
                out[ti] = Some(match_one(t, &mut z_t, &mut d2, &mut scratch));
            }
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drawn_between_respects_weights_zeros_and_boundaries() {
        let w = [0.0, 1.0, 0.0, 3.0, 0.0];
        let first = [0, 0, 0, 0, 0, 2, 4];
        let end = [5, 5, 5, 5, 1, 3, 5];
        let u = [0.0, 0.249, 0.25, 0.9999, 0.5, 0.5, 0.5];
        assert_eq!(
            drawn_between(&w, &first, &end, &u),
            vec![1, 1, 3, 3, -1, -1, -1]
        );
    }

    #[test]
    fn drawn_between_handles_u_equal_one() {
        let w = [1.0, 2.0, 0.0];
        assert_eq!(drawn_between(&w, &[0], &[3], &[1.0]), vec![1]);
    }

    #[test]
    fn nearest_window_expands_ties_and_handles_all_zeros() {
        let vals = [1.0, 2.0, 3.0, 3.0, 4.0];
        assert_eq!(nearest_window(&vals, 2.5, 2, 4.0), (1, 4));
        assert_eq!(nearest_window(&vals, 10.0, 2, 4.0), (2, 5));
        assert_eq!(nearest_window(&[0.0, 0.0, 0.0], 0.0, 2, 0.0), (0, 3));
        assert_eq!(nearest_window(&[5.0], 2.0, 5, 5.0), (0, 1));
    }

    #[test]
    fn ranked_draw_sorts_within_each_cell() {
        let value = [30.0, 10.0, 20.0, 5.0, 1.0];
        let w = [1.0, 1.0, 2.0, 1.0, 3.0];
        let donor_cell = [0, 0, 0, 1, 1];
        let (order, at) = ranked_draw(&value, &w, &donor_cell, 2, &[0.1, 0.6, 0.8], &[0, 0, 1]);
        // Cell 0 sorted: idx 1 (10, w=1), idx 2 (20, w=2), idx 0 (30, w=1) -> total 4
        // Cell 1 sorted: idx 4 (1, w=3), idx 3 (5, w=1) -> total 4
        assert_eq!(order, vec![1, 2, 0, 4, 3]);
        assert_eq!(at, vec![0, 1, 4]);
    }
}
