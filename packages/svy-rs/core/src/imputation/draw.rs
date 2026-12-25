//! Weighted donor draws and predictive mean matching windows.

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
