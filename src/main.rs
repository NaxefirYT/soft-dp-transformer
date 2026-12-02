mod dp;
mod math;
mod optim;
mod plot;
mod transformer;

use std::fs;
use std::path::Path;

use dp::{
    evaluate_policy, extract_policy, hopfield_energy, hopfield_update_step,
    scaled_dot_product_attention, soft_bellman_residual_and_grad, solve_exact_bellman,
    solve_soft_dp, MinimaxProblem,
};
use math::{Mat, Rng};
use optim::{EsaulovCgd, Optimizer, StandardGd};
use plot::{save_transformer_svg, save_two_panel_svg, LegendPos, Marker, Panel, Series};
use transformer::SoftDpTransformer;

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

fn mean_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum::<f64>() / a.len() as f64
}

fn policy_match_pct(a: &[usize], b: &[usize]) -> f64 {
    let matched = a.iter().zip(b).filter(|(x, y)| x == y).count();
    100.0 * matched as f64 / a.len() as f64
}

fn experiment_soft_dp(prob: &MinimaxProblem, out_dir: &Path) {
    println!("=== Эксперимент 1: Soft DP (число приближений L и параметр LSE beta) ===");
    let (v_exact, pi_exact, exact_iters) = solve_exact_bellman(prob, 1e-10, 500);
    let mean_v = v_exact.iter().sum::<f64>() / v_exact.len() as f64;
    println!("Точный Беллман: {exact_iters} итераций, среднее V* = {mean_v:.4}");

    let betas = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0];
    let ls = [1usize, 2, 4, 6, 10, 15, 25, 40];
    let colors = [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b",
    ];

    let mut left_series = Vec::new();
    println!("beta | L=10: err / match / gap | L=25: err / match / gap");
    for (&beta, &color) in betas.iter().zip(&colors) {
        let mut errs = Vec::with_capacity(ls.len());
        let mut row10 = (0.0, 0.0, 0.0);
        let mut row25 = (0.0, 0.0, 0.0);

        for &l in &ls {
            let (vs, pis) = solve_soft_dp(prob, beta, l);
            let err = max_abs_diff(&vs, &v_exact);
            let m = policy_match_pct(&pis, &pi_exact);
            let v_pi = evaluate_policy(prob, &pis, 1e-10);
            let gap = mean_abs_diff(&v_pi, &v_exact);
            errs.push(err);
            if l == 10 {
                row10 = (err, m, gap);
            } else if l == 25 {
                row25 = (err, m, gap);
            }
        }
        println!(
            "{beta:4.1} | {:5.3} / {:5.1}% / {:.4} | {:5.3} / {:5.1}% / {:.4}",
            row10.0, row10.1, row10.2, row25.0, row25.1, row25.2
        );
        left_series.push(Series {
            label: format!("β = {beta}"),
            xs: ls.iter().map(|&x| x as f64).collect(),
            ys: errs,
            color,
            dashed: false,
            marker: Marker::Circle,
        });
    }

    let b_grid: Vec<f64> = (0..40).map(|i| 0.5 + 0.6 * i as f64).collect();
    let emp_inf: Vec<f64> = b_grid
        .iter()
        .map(|&b| max_abs_diff(&solve_soft_dp(prob, b, 60).0, &v_exact))
        .collect();
    let bound_inf: Vec<f64> = b_grid
        .iter()
        .map(|&b| {
            ((prob.n_actions as f64).ln() + (prob.n_scenarios as f64).ln())
                / (b * (1.0 - prob.gamma))
        })
        .collect();

    let left = Panel {
        title: "Сходимость Soft DP к точному решению Беллмана".into(),
        x_label: "Число приближений (итераций) L".into(),
        y_label: "Ошибка ||V_β^(L) − V*||_∞ (лог. шкала)".into(),
        log_y: true,
        legend: LegendPos::BottomLeft,
        series: left_series,
    };
    let right = Panel {
        title: "Точность LSE-регуляризации в зависимости от β".into(),
        x_label: "Параметр LSE-сглаживания β".into(),
        y_label: "Ошибка аппроксимации".into(),
        log_y: true,
        legend: LegendPos::TopRight,
        series: vec![
            Series {
                label: "Фактическая ошибка ||V_β* − V*||_∞".into(),
                xs: b_grid.clone(),
                ys: emp_inf,
                color: "#1f77b4",
                dashed: false,
                marker: Marker::None,
            },
            Series {
                label: "Теорет. граница (ln M + ln K)/(β(1−γ))".into(),
                xs: b_grid,
                ys: bound_inf,
                color: "#ff7f0e",
                dashed: true,
                marker: Marker::None,
            },
        ],
    };
    save_two_panel_svg(&out_dir.join("soft_dp_approx.svg"), &left, &right);
}

fn ravine_val_grad(p: &[f64]) -> (f64, [f64; 2]) {
    let (x, y) = (p[0], p[1]);
    let val = 0.5 * (x * x + 25.0 * y * y) + 0.15 * (1.0 - (5.0 * x).cos() * (5.0 * y).cos());
    let gx = x + 0.75 * (5.0 * x).sin() * (5.0 * y).cos();
    let gy = 25.0 * y + 0.75 * (5.0 * x).cos() * (5.0 * y).sin();
    (val, [gx, gy])
}

fn experiment_esaulov_cgd(prob: &MinimaxProblem, out_dir: &Path) {
    println!("\n=== Эксперимент 2: Метод свёрточного градиентного спуска Есаулова vs GD ===");

    let lr_r = 0.082;
    let steps_r = 100;
    let mut p_gd = [2.2, 0.85];
    let mut p_cgd = p_gd;
    let mut opt_gd = StandardGd::new(lr_r);
    let mut opt_cgd = EsaulovCgd::new(lr_r, 5, 1.6);

    let mut hist_gd_r = Vec::with_capacity(steps_r);
    let mut hist_cgd_r = Vec::with_capacity(steps_r);
    for _ in 0..steps_r {
        let (v1, g1) = ravine_val_grad(&p_gd);
        hist_gd_r.push(v1);
        opt_gd.step(&mut [&mut p_gd], &[&g1]);

        let (v2, g2) = ravine_val_grad(&p_cgd);
        hist_cgd_r.push(v2);
        opt_cgd.step(&mut [&mut p_cgd], &[&g2]);
    }
    println!(
        "Овражная задача ({steps_r} шагов, lr={lr_r}): GD = {:.2e} | Есаулов CGD = {:.2e}",
        hist_gd_r.last().unwrap(),
        hist_cgd_r.last().unwrap()
    );

    let (v_exact, _, _) = solve_exact_bellman(prob, 1e-10, 500);
    let beta = 10.0;
    let steps_b = 300;
    let lr_b = 12.0;
    let mut v_gd = vec![0.0; prob.n_states];
    let mut v_cgd = vec![0.0; prob.n_states];
    let mut opt_gd_b = StandardGd::new(lr_b);
    let mut opt_cgd_b = EsaulovCgd::new(lr_b, 5, 1.6);

    let mut loss_gd = Vec::with_capacity(steps_b);
    let mut loss_cgd = Vec::with_capacity(steps_b);
    for _ in 0..steps_b {
        let (l1, g1) = soft_bellman_residual_and_grad(prob, &v_gd, beta);
        loss_gd.push(l1);
        opt_gd_b.step(&mut [&mut v_gd], &[&g1]);

        let (l2, g2) = soft_bellman_residual_and_grad(prob, &v_cgd, beta);
        loss_cgd.push(l2);
        opt_cgd_b.step(&mut [&mut v_cgd], &[&g2]);
    }
    println!(
        "LSE-невязка Беллмана ({steps_b} шагов, beta={beta}, lr={lr_b}):\n  GD:          loss={:.2e}, MAE(V*)={:.4}\n  Есаулов CGD: loss={:.2e}, MAE(V*)={:.4}",
        loss_gd.last().unwrap(),
        mean_abs_diff(&v_gd, &v_exact),
        loss_cgd.last().unwrap(),
        mean_abs_diff(&v_cgd, &v_exact),
    );

    let xs_r: Vec<f64> = (0..steps_r).map(|i| i as f64).collect();
    let xs_b: Vec<f64> = (0..steps_b).map(|i| i as f64).collect();
    let left = Panel {
        title: "Овражная нелинейная задача с осцилляциями".into(),
        x_label: "Итерация".into(),
        y_label: "Значение целевой функции (лог. шкала)".into(),
        log_y: true,
        legend: LegendPos::TopLeft,
        series: vec![
            Series {
                label: "Классический GD".into(),
                xs: xs_r.clone(),
                ys: hist_gd_r,
                color: "#1f77b4",
                dashed: false,
                marker: Marker::None,
            },
            Series {
                label: "Свёрточный GD (Есаулов, W=5)".into(),
                xs: xs_r,
                ys: hist_cgd_r,
                color: "#ff7f0e",
                dashed: false,
                marker: Marker::None,
            },
        ],
    };
    let right = Panel {
        title: "Прямая LSE-оптимизация уравнения Беллмана (β=10.0)".into(),
        x_label: "Итерация".into(),
        y_label: "LSE-невязка Беллмана L_β(V)".into(),
        log_y: true,
        legend: LegendPos::TopRight,
        series: vec![
            Series {
                label: "Классический GD".into(),
                xs: xs_b.clone(),
                ys: loss_gd,
                color: "#1f77b4",
                dashed: false,
                marker: Marker::None,
            },
            Series {
                label: "Свёрточный GD (Есаулов, W=5)".into(),
                xs: xs_b,
                ys: loss_cgd,
                color: "#ff7f0e",
                dashed: false,
                marker: Marker::None,
            },
        ],
    };
    save_two_panel_svg(&out_dir.join("esaulov_vs_gd.svg"), &left, &right);
}

fn experiment_transformer(prob: &MinimaxProblem, out_dir: &Path) {
    println!("\n=== Эксперимент 3: Нейросеть SoftDpTransformer (обучение без учителя) ===");
    let (v_exact, pi_exact, _) = solve_exact_bellman(prob, 1e-10, 500);
    let beta = 10.0;
    let steps = 600;
    let lr = 0.25;

    let mut net_gd = SoftDpTransformer::new(5, 16, 4, 1.0, 12);
    let mut opt_gd = StandardGd::new(lr);
    let hist_gd = net_gd.train(prob, beta, steps, &mut opt_gd);

    let mut net_cgd = SoftDpTransformer::new(5, 16, 4, 1.0, 12);
    let mut opt_cgd = EsaulovCgd::new(lr, 5, 1.5);
    let hist_cgd = net_cgd.train(prob, beta, steps, &mut opt_cgd);

    let (x, bias) = SoftDpTransformer::build_features_and_bias(prob);
    let (v_gd, _) = net_gd.forward(&x, &bias);
    let (v_cgd, cache_cgd) = net_cgd.forward(&x, &bias);

    let pi_gd = extract_policy(prob, &v_gd);
    let pi_cgd = extract_policy(prob, &v_cgd);
    let gap_gd = mean_abs_diff(&evaluate_policy(prob, &pi_gd, 1e-10), &v_exact);
    let gap_cgd = mean_abs_diff(&evaluate_policy(prob, &pi_cgd, 1e-10), &v_exact);

    println!(
        "Transformer + GD ({steps} ит.):          loss={:.2e}, MAE={:.4}, match={:.1}%, gap={:.4}",
        hist_gd.loss.last().unwrap(),
        hist_gd.mae_exact.last().unwrap(),
        policy_match_pct(&pi_gd, &pi_exact),
        gap_gd
    );
    println!(
        "Transformer + Есаулов CGD ({steps} ит.): loss={:.2e}, MAE={:.4}, match={:.1}%, gap={:.4}",
        hist_cgd.loss.last().unwrap(),
        hist_cgd.mae_exact.last().unwrap(),
        policy_match_pct(&pi_cgd, &pi_exact),
        gap_cgd
    );

    println!("Влияние числа слоёв L (блоков Soft Hopfield / Attention):");
    for l in [1usize, 2, 4, 6] {
        let mut net_l = SoftDpTransformer::new(5, 16, l, 1.0, 12);
        let mut opt_l = EsaulovCgd::new(lr, 5, 1.5);
        let hl = net_l.train(prob, beta, steps, &mut opt_l);
        let (vl, _) = net_l.forward(&x, &bias);
        let pil = extract_policy(prob, &vl);
        println!(
            "  L={l}: loss={:.2e}, MAE={:.4}, match={:.1}%",
            hl.loss.last().unwrap(),
            hl.mae_exact.last().unwrap(),
            policy_match_pct(&pil, &pi_exact)
        );
    }

    let iters: Vec<f64> = (0..steps).map(|i| i as f64).collect();
    let states: Vec<f64> = (0..prob.n_states).map(|i| i as f64).collect();
    let (v_soft15, _) = solve_soft_dp(prob, beta, 15);

    let loss_panel = Panel {
        title: "Обучение SoftDpTransformer".into(),
        x_label: "Итерация обучения".into(),
        y_label: "LSE-невязка Беллмана".into(),
        log_y: true,
        legend: LegendPos::TopRight,
        series: vec![
            Series {
                label: "Transformer + GD".into(),
                xs: iters.clone(),
                ys: hist_gd.loss,
                color: "#1f77b4",
                dashed: false,
                marker: Marker::None,
            },
            Series {
                label: "Transformer + Есаулов CGD".into(),
                xs: iters,
                ys: hist_cgd.loss,
                color: "#ff7f0e",
                dashed: false,
                marker: Marker::None,
            },
        ],
    };
    let value_panel = Panel {
        title: "Сравнение приближений функции ценности".into(),
        x_label: "Состояние s".into(),
        y_label: "Минимаксная функция ценности V(s)".into(),
        log_y: false,
        legend: LegendPos::TopLeft,
        series: vec![
            Series {
                label: "Точный Беллман V*(s)".into(),
                xs: states.clone(),
                ys: v_exact,
                color: "#111111",
                dashed: false,
                marker: Marker::Circle,
            },
            Series {
                label: "Soft DP (β=10, L=15)".into(),
                xs: states.clone(),
                ys: v_soft15,
                color: "#1f77b4",
                dashed: true,
                marker: Marker::Square,
            },
            Series {
                label: "SoftDpTransformer (Есаулов CGD)".into(),
                xs: states,
                ys: v_cgd,
                color: "#ff7f0e",
                dashed: true,
                marker: Marker::Triangle,
            },
        ],
    };
    let attn_last = &cache_cgd.layers.last().unwrap().attn;
    save_transformer_svg(
        &out_dir.join("transformer_solver.svg"),
        &loss_panel,
        &value_panel,
        attn_last,
    );
}

fn check_hopfield_attention() {
    let mut rng = Rng::new(11);
    let (d, m) = (8, 6);
    let patterns = Mat::random_normal(d, m, 1.0, &mut rng);
    let xi: Vec<f64> = (0..d).map(|_| rng.normal()).collect();
    let beta = 1.0 / (d as f64).sqrt();

    let e0 = hopfield_energy(&xi, &patterns, beta);
    let xi_hopf = hopfield_update_step(&xi, &patterns, beta);
    let e1 = hopfield_energy(&xi_hopf, &patterns, beta);

    let q = Mat::from_vec(1, d, xi);
    let kt = patterns.transpose();
    let xi_attn = scaled_dot_product_attention(&q, &kt, &kt, beta).data;
    let diff = max_abs_diff(&xi_hopf, &xi_attn);
    println!("Проверка Soft Hopfield == Attention: max_diff = {diff:.2e}, E: {e0:.4} -> {e1:.4}\n");
}

fn main() {
    let out_dir = Path::new("results");
    fs::create_dir_all(out_dir).expect("failed to create results directory");

    check_hopfield_attention();
    let prob = MinimaxProblem::generate(12, 4, 3, 0.85, 42);
    experiment_soft_dp(&prob, out_dir);
    experiment_esaulov_cgd(&prob, out_dir);
    experiment_transformer(&prob, out_dir);
    println!("\nГрафики сохранены в ./results/");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bellman_residual_gradient_matches_finite_diff() {
        let prob = MinimaxProblem::generate(12, 4, 3, 0.85, 42);
        let mut rng = Rng::new(7);
        let v0: Vec<f64> = (0..prob.n_states).map(|_| 5.0 + rng.normal()).collect();
        let beta = 3.0;
        let (_, grad_an) = soft_bellman_residual_and_grad(&prob, &v0, beta);

        let eps = 1e-6;
        let mut max_err = 0.0f64;
        for i in 0..prob.n_states {
            let mut vp = v0.clone();
            let mut vm = v0.clone();
            vp[i] += eps;
            vm[i] -= eps;
            let lp = soft_bellman_residual_and_grad(&prob, &vp, beta).0;
            let lm = soft_bellman_residual_and_grad(&prob, &vm, beta).0;
            let g_num = (lp - lm) / (2.0 * eps);
            max_err = max_err.max((grad_an[i] - g_num).abs());
        }
        assert!(max_err < 1e-6, "max_err = {max_err}");
    }

    #[test]
    fn soft_hopfield_equals_transformer_attention() {
        let mut rng = Rng::new(11);
        let (d, m) = (8, 6);
        let patterns = Mat::random_normal(d, m, 1.0, &mut rng);
        let xi: Vec<f64> = (0..d).map(|_| rng.normal()).collect();
        let beta = 1.0 / (d as f64).sqrt();

        let e_before = hopfield_energy(&xi, &patterns, beta);
        let xi_hopf = hopfield_update_step(&xi, &patterns, beta);
        let e_after = hopfield_energy(&xi_hopf, &patterns, beta);

        let q = Mat::from_vec(1, d, xi);
        let k = patterns.transpose();
        let v = patterns.transpose();
        let xi_attn = scaled_dot_product_attention(&q, &k, &v, beta).data;

        let diff = max_abs_diff(&xi_hopf, &xi_attn);
        assert!(diff < 1e-12, "Hopfield != Attention: {diff}");
        assert!(e_after <= e_before + 1e-12, "Hopfield energy did not decrease");
    }

    #[test]
    fn transformer_backprop_matches_finite_diff() {
        let prob = MinimaxProblem::generate(8, 3, 2, 0.85, 9);
        let mut net = SoftDpTransformer::new(5, 6, 3, 1.0, 1);
        let (x, bias) = SoftDpTransformer::build_features_and_bias(&prob);
        let (v_hat, cache) = net.forward(&x, &bias);
        let (_, dv_hat) = soft_bellman_residual_and_grad(&prob, &v_hat, 2.0);
        let grads = net.backward(&dv_hat, &cache);

        let eps = 1e-6;
        let mut max_err = 0.0f64;
        for t_idx in 0..grads.len() {
            let check_n = grads[t_idx].len().min(3);
            for k in 0..check_n {
                let orig = net.params_mut()[t_idx][k];
                net.params_mut()[t_idx][k] = orig + eps;
                let lp = soft_bellman_residual_and_grad(&prob, &net.forward(&x, &bias).0, 2.0).0;
                net.params_mut()[t_idx][k] = orig - eps;
                let lm = soft_bellman_residual_and_grad(&prob, &net.forward(&x, &bias).0, 2.0).0;
                net.params_mut()[t_idx][k] = orig;

                let g_num = (lp - lm) / (2.0 * eps);
                max_err = max_err.max((grads[t_idx][k] - g_num).abs());
            }
        }
        assert!(max_err < 1e-5, "backprop max_err = {max_err}");
    }

    #[test]
    fn soft_dp_respects_theoretical_error_bound() {
        let prob = MinimaxProblem::generate(12, 4, 3, 0.85, 42);
        let (v_exact, _, _) = solve_exact_bellman(&prob, 1e-10, 500);
        let beta = 5.0;
        let l = 15;
        let (v_soft_inf, _) = solve_soft_dp(&prob, beta, 300);
        let (v_soft_l, _) = solve_soft_dp(&prob, beta, l);

        let emp_err = max_abs_diff(&v_soft_l, &v_exact);
        let v_norm = v_soft_inf.iter().map(|x| x.abs()).fold(0.0, f64::max);
        let bound = prob.gamma.powi(l as i32) * v_norm
            + ((prob.n_actions as f64).ln() + (prob.n_scenarios as f64).ln())
                / (beta * (1.0 - prob.gamma));
        assert!(emp_err <= bound + 1e-9, "emp={emp_err}, bound={bound}");
    }
}
