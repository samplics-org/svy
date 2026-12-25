//! Criterion micro-benchmarks of the imputation, replicate-estimation, linearization, and GLM refit kernels.
//! - Run with `cargo bench -p svy-core --bench imputation_bench` (or `make bench-svy-rs`).
//! - Deterministic inputs (fixed LCG/modular sequences, no external RNG) at 32k and 150k rows, 50 cells, 25% missing.

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use ndarray::{Array2, array};

use svy_core::imputation::ImputerMethod;
use svy_core::imputation::imputer::ImputerState;
use svy_core::imputation::linearize::{LinearizedAccumulator, StatisticSpec};
use svy_core::imputation::reimpute_est::{ImputerRef, ReimputeEstKind, reimpute_estimate};
use svy_core::regression::glm::fit_glm_reps_imputed;

const SIZES: [usize; 2] = [32_000, 150_000];
const N_CELLS: usize = 50;
const N_REPS: usize = 50;
const M_IMPUTATIONS: usize = 10;

struct BenchInputs {
    x: Array2<f64>,
    y: Vec<f64>,
    y_codes: Vec<i64>,
    order: Vec<i64>,
    cell: Vec<i64>,
    group: Vec<i64>,
    taker: Vec<bool>,
    w: Vec<f64>,
    rep_w: Array2<f64>,
    scope: Vec<usize>,
    in_domain: Vec<bool>,
}

fn make_inputs(n: usize) -> BenchInputs {
    let mut x = Array2::<f64>::zeros((n, 3));
    let mut y = Vec::with_capacity(n);
    let mut y_codes = Vec::with_capacity(n);
    let mut order = Vec::with_capacity(n);
    let mut cell = Vec::with_capacity(n);
    let mut group = Vec::with_capacity(n);
    let mut taker = Vec::with_capacity(n);
    let mut w = Vec::with_capacity(n);
    let mut rep_w = Array2::<f64>::zeros((N_REPS, n));

    for i in 0..n {
        let x1 = 1.0 + ((i * 17 + 3) % 97) as f64 * 0.1;
        let x2 = -2.0 + ((i * 31 + 11) % 89) as f64 * 0.05;
        let c = (i % N_CELLS) as i64;
        let g = (i % 8) as i64;
        let is_taker = (i % 4) == 0;
        let wi = 0.5 + ((i * 13) % 11) as f64 * 0.25;
        let noise = ((i * 29 + 7) % 41) as f64 * 0.08 - 1.6;
        let yi = if is_taker {
            0.0
        } else {
            5.0 + 1.8 * x1 - 0.9 * x2 + 0.3 * (c as f64) + noise
        };
        x[[i, 0]] = 1.0;
        x[[i, 1]] = x1;
        x[[i, 2]] = x2;
        y.push(yi);
        y_codes.push((i % 5) as i64);
        order.push((i % 5) as i64);
        cell.push(c);
        group.push(g);
        taker.push(is_taker);
        w.push(wi);
        for r in 0..N_REPS {
            let psu = i % 25;
            rep_w[[r, i]] = if psu == (r % 25) { 0.0 } else { wi * 1.04 };
        }
    }

    BenchInputs {
        x,
        y,
        y_codes,
        order,
        cell,
        group,
        taker,
        w,
        rep_w,
        scope: (0..n).collect(),
        in_domain: vec![true; n],
    }
}

fn bench_fit_single(c: &mut Criterion) {
    let mut g = c.benchmark_group("imputation_fit");
    g.sample_size(15);
    for &n in &SIZES {
        let d = make_inputs(n);
        let x_const = Array2::<f64>::ones((n, 1));
        let x_ratio = d.x.slice(ndarray::s![.., 1..2]).to_owned();
        g.throughput(Throughput::Elements(n as u64));

        for (label, method, add_res, n_donors, x_in) in [
            ("mean", ImputerMethod::Mean, false, 0, &x_const),
            ("ratio", ImputerMethod::Ratio, false, 0, &x_ratio),
            ("regression_resid", ImputerMethod::Regression, true, 0, &d.x),
            ("hotdeck", ImputerMethod::Hotdeck, false, 0, &x_const),
            ("pmm5", ImputerMethod::Pmm, false, 5, &d.x),
        ] {
            g.bench_with_input(BenchmarkId::new(label, n), &n, |b, _| {
                b.iter(|| {
                    black_box(
                        ImputerState::fit_from_seed(
                            method,
                            add_res,
                            n_donors,
                            true,
                            x_in.clone(),
                            d.y.clone(),
                            d.order.clone(),
                            &d.cell,
                            N_CELLS,
                            d.taker.clone(),
                            &d.w,
                            42,
                            false,
                        )
                        .unwrap(),
                    )
                });
            });
        }
    }
    g.finish();
}

fn bench_mi_batch(c: &mut Criterion) {
    let mut g = c.benchmark_group("imputation_mi10_batch");
    g.sample_size(10);
    for &n in &SIZES {
        let d = make_inputs(n);
        let x_const = Array2::<f64>::ones((n, 1));
        g.throughput(Throughput::Elements((n * M_IMPUTATIONS) as u64));

        for (label, method, add_res, n_donors, x_in) in [
            ("hotdeck", ImputerMethod::Hotdeck, false, 0, &x_const),
            ("regression_resid", ImputerMethod::Regression, true, 0, &d.x),
            ("pmm5", ImputerMethod::Pmm, false, 5, &d.x),
        ] {
            g.bench_with_input(BenchmarkId::new(label, n), &n, |b, _| {
                b.iter(|| {
                    black_box(
                        ImputerState::impute_batch(
                            method,
                            add_res,
                            n_donors,
                            true,
                            x_in.view(),
                            &d.y,
                            &d.order,
                            &d.cell,
                            N_CELLS,
                            &d.taker,
                            &d.w,
                            M_IMPUTATIONS,
                            42,
                        )
                        .unwrap(),
                    )
                });
            });
        }
    }
    g.finish();
}

fn bench_reimpute_and_estimate(c: &mut Criterion) {
    let mut g = c.benchmark_group("imputation_reimpute_r50");
    g.sample_size(10);
    for &n in &SIZES {
        let d = make_inputs(n);
        let x_const = Array2::<f64>::ones((n, 1));
        let st_reg = ImputerState::fit_from_seed(
            ImputerMethod::Regression,
            true,
            0,
            true,
            d.x.clone(),
            d.y.clone(),
            d.order.clone(),
            &d.cell,
            N_CELLS,
            d.taker.clone(),
            &d.w,
            42,
            false,
        )
        .unwrap();
        let st_hd = ImputerState::fit_from_seed(
            ImputerMethod::Hotdeck,
            false,
            0,
            false,
            x_const,
            d.y.clone(),
            d.order.clone(),
            &d.cell,
            N_CELLS,
            d.taker.clone(),
            &d.w,
            42,
            false,
        )
        .unwrap();
        let y_completed = st_reg.value.clone();
        g.throughput(Throughput::Elements((n * N_REPS) as u64));

        g.bench_with_input(BenchmarkId::new("reimpute_batch_reg", n), &n, |b, _| {
            b.iter(|| black_box(st_reg.reimpute_batch(d.rep_w.view(), true).unwrap()));
        });

        g.bench_with_input(BenchmarkId::new("reimpute_est_total_by8", n), &n, |b, _| {
            let y_ref = ImputerRef {
                state: &st_reg,
                scope: &d.scope,
            };
            b.iter(|| {
                black_box(
                    reimpute_estimate(
                        &ReimputeEstKind::Total,
                        8,
                        Some(&y_completed),
                        None,
                        None,
                        &d.group,
                        &d.in_domain,
                        d.rep_w.view(),
                        Some(y_ref.state).map(|s| ImputerRef {
                            state: s,
                            scope: y_ref.scope,
                        }),
                        None,
                        None,
                        false,
                        false,
                        true,
                    )
                    .unwrap(),
                )
            });
        });

        g.bench_with_input(BenchmarkId::new("reimpute_est_prop_by8", n), &n, |b, _| {
            b.iter(|| {
                black_box(
                    reimpute_estimate(
                        &ReimputeEstKind::Prop { n_levels: 5 },
                        8,
                        None,
                        Some(&d.y_codes),
                        None,
                        &d.group,
                        &d.in_domain,
                        d.rep_w.view(),
                        Some(ImputerRef {
                            state: &st_hd,
                            scope: &d.scope,
                        }),
                        None,
                        None,
                        false,
                        false,
                        true,
                    )
                    .unwrap(),
                )
            });
        });
    }
    g.finish();
}

fn bench_linearize_and_glm_reps(c: &mut Criterion) {
    let mut g = c.benchmark_group("imputation_linearize_and_glm");
    g.sample_size(10);
    let n = SIZES[0];
    let d = make_inputs(n);
    let st_reg = ImputerState::fit_from_seed(
        ImputerMethod::Regression,
        true,
        0,
        true,
        d.x.clone(),
        d.y.clone(),
        d.order.clone(),
        &d.cell,
        N_CELLS,
        d.taker.clone(),
        &d.w,
        42,
        false,
    )
    .unwrap();
    let y_completed = st_reg.value.clone();
    let total_w: f64 = d.w.iter().sum();
    let mean_y: f64 = y_completed
        .iter()
        .zip(&d.w)
        .map(|(yv, wv)| yv * wv)
        .sum::<f64>()
        / total_w;
    let coef = array![[-mean_y / total_w, 1.0 / total_w]];
    let stat_group = vec![0i64; 1];
    let group_zero = vec![0i64; n];
    let fraction = vec![0.1f64; n];
    g.throughput(Throughput::Elements(n as u64));

    g.bench_with_input(
        BenchmarkId::new("linearize_reg_donor_pass", n),
        &n,
        |b, _| {
            b.iter(|| {
                let mut acc =
                    LinearizedAccumulator::new(n, 1, d.w.clone(), Some(fraction.clone())).unwrap();
                let spec = StatisticSpec {
                    y_f64: Some(&y_completed),
                    y_codes: None,
                    x: None,
                    coef: coef.view(),
                    stat_group: &stat_group,
                    levels: 0,
                    origin: (0.0, 0.0),
                };
                acc.add_base_scores(&[0], &spec, &group_zero).unwrap();
                acc.add_donor_contribution(
                    &st_reg,
                    &d.scope,
                    &[0],
                    &spec,
                    &group_zero,
                    true,
                    false,
                )
                .unwrap();
                black_box(acc)
            });
        },
    );

    // Column-major design matrix (n * 3) for fused replicate GLM refits.
    let mut x_cm = vec![0.0f64; n * 3];
    for j in 0..3 {
        for i in 0..n {
            x_cm[j * n + i] = d.x[[i, j]];
        }
    }
    let x_names = vec![
        "_intercept_".to_string(),
        "x1".to_string(),
        "x2".to_string(),
    ];
    let offset = vec![0.0f64; n];
    let valid = vec![true; n];

    g.bench_with_input(
        BenchmarkId::new("glm_reps_imputed_r50_gaussian", n),
        &n,
        |b, _| {
            b.iter(|| {
                black_box(
                    fit_glm_reps_imputed(
                        &y_completed,
                        "y",
                        &x_cm,
                        &x_names,
                        &offset,
                        &valid,
                        None,
                        d.rep_w.view(),
                        Some(ImputerRef {
                            state: &st_reg,
                            scope: &d.scope,
                        }),
                        &[],
                        None,
                        true,
                        "gaussian",
                        "identity",
                        None,
                        1e-8,
                        100,
                    )
                    .unwrap(),
                )
            });
        },
    );
    g.finish();
}

criterion_group!(
    benches,
    bench_fit_single,
    bench_mi_batch,
    bench_reimpute_and_estimate,
    bench_linearize_and_glm_reps,
);
criterion_main!(benches);
