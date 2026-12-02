use crate::math::{dot, lse_max, lse_min, softmax_rows, softmax_slice, Mat, Rng};

pub struct MinimaxProblem {
    pub n_states: usize,
    pub n_actions: usize,
    pub n_scenarios: usize,
    pub gamma: f64,
    costs: Vec<f64>,
    next_state: Vec<usize>,
}

impl MinimaxProblem {
    pub fn generate(
        n_states: usize,
        n_actions: usize,
        n_scenarios: usize,
        gamma: f64,
        seed: u64,
    ) -> Self {
        let mut rng = Rng::new(seed);
        let total = n_states * n_actions * n_scenarios;
        let mut costs = vec![0.0; total];
        let mut next_state = vec![0usize; total];

        let denom = (n_states.saturating_sub(1)).max(1) as f64;
        for s in 0..n_states {
            let pos_s = s as f64 / denom;
            for a in 0..n_actions {
                let base = (s + a + 1) % n_states;
                for w in 0..n_scenarios {
                    let ns = (base + w + n_states - 1) % n_states;
                    let pos_ns = ns as f64 / denom;
                    let idx = (s * n_actions + a) * n_scenarios + w;
                    next_state[idx] = ns;
                    costs[idx] = 0.5 + 2.0 * (pos_ns - pos_s).abs() + rng.uniform(0.0, 1.5);
                }
            }
        }

        Self {
            n_states,
            n_actions,
            n_scenarios,
            gamma,
            costs,
            next_state,
        }
    }

    #[inline]
    pub fn cost(&self, s: usize, a: usize, w: usize) -> f64 {
        self.costs[(s * self.n_actions + a) * self.n_scenarios + w]
    }

    #[inline]
    pub fn next(&self, s: usize, a: usize, w: usize) -> usize {
        self.next_state[(s * self.n_actions + a) * self.n_scenarios + w]
    }
}

pub fn exact_bellman_step(prob: &MinimaxProblem, v: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; prob.n_states];
    for s in 0..prob.n_states {
        let mut best_a = f64::INFINITY;
        for a in 0..prob.n_actions {
            let mut worst_w = f64::NEG_INFINITY;
            for w in 0..prob.n_scenarios {
                let val = prob.cost(s, a, w) + prob.gamma * v[prob.next(s, a, w)];
                if val > worst_w {
                    worst_w = val;
                }
            }
            if worst_w < best_a {
                best_a = worst_w;
            }
        }
        out[s] = best_a;
    }
    out
}

pub fn solve_exact_bellman(
    prob: &MinimaxProblem,
    tol: f64,
    max_iter: usize,
) -> (Vec<f64>, Vec<usize>, usize) {
    let mut v = vec![0.0; prob.n_states];
    let mut iters = max_iter;
    for it in 1..=max_iter {
        let next = exact_bellman_step(prob, &v);
        let diff = v
            .iter()
            .zip(&next)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        v = next;
        if diff < tol {
            iters = it;
            break;
        }
    }
    let pi = extract_policy(prob, &v);
    (v, pi, iters)
}

pub struct SoftStepResult {
    pub v_next: Vec<f64>,
    pub pi_a: Vec<Vec<f64>>,
    pub p_w: Vec<Vec<Vec<f64>>>,
}

pub fn soft_bellman_step(prob: &MinimaxProblem, v: &[f64], beta: f64) -> SoftStepResult {
    let mut v_next = vec![0.0; prob.n_states];
    let mut pi_a = Vec::with_capacity(prob.n_states);
    let mut p_w = Vec::with_capacity(prob.n_states);

    for s in 0..prob.n_states {
        let mut q_sa = vec![0.0; prob.n_actions];
        let mut p_w_s = Vec::with_capacity(prob.n_actions);
        for a in 0..prob.n_actions {
            let q_saw: Vec<f64> = (0..prob.n_scenarios)
                .map(|w| prob.cost(s, a, w) + prob.gamma * v[prob.next(s, a, w)])
                .collect();
            q_sa[a] = lse_max(&q_saw, beta);
            let scaled: Vec<f64> = q_saw.iter().map(|&x| beta * x).collect();
            p_w_s.push(softmax_slice(&scaled));
        }
        v_next[s] = lse_min(&q_sa, beta);
        let neg_scaled: Vec<f64> = q_sa.iter().map(|&x| -beta * x).collect();
        pi_a.push(softmax_slice(&neg_scaled));
        p_w.push(p_w_s);
    }

    SoftStepResult { v_next, pi_a, p_w }
}

pub fn solve_soft_dp(prob: &MinimaxProblem, beta: f64, n_approx: usize) -> (Vec<f64>, Vec<usize>) {
    let mut v = vec![0.0; prob.n_states];
    for _ in 0..n_approx {
        v = soft_bellman_step(prob, &v, beta).v_next;
    }
    let pi = extract_policy(prob, &v);
    (v, pi)
}

pub fn extract_policy(prob: &MinimaxProblem, v: &[f64]) -> Vec<usize> {
    let mut policy = vec![0usize; prob.n_states];
    for s in 0..prob.n_states {
        let mut best_a = 0;
        let mut best_val = f64::INFINITY;
        for a in 0..prob.n_actions {
            let worst_w = (0..prob.n_scenarios)
                .map(|w| prob.cost(s, a, w) + prob.gamma * v[prob.next(s, a, w)])
                .fold(f64::NEG_INFINITY, f64::max);
            if worst_w < best_val {
                best_val = worst_w;
                best_a = a;
            }
        }
        policy[s] = best_a;
    }
    policy
}

pub fn evaluate_policy(prob: &MinimaxProblem, policy: &[usize], tol: f64) -> Vec<f64> {
    let mut v = vec![0.0; prob.n_states];
    for _ in 0..500 {
        let mut next = vec![0.0; prob.n_states];
        for s in 0..prob.n_states {
            let a = policy[s];
            next[s] = (0..prob.n_scenarios)
                .map(|w| prob.cost(s, a, w) + prob.gamma * v[prob.next(s, a, w)])
                .fold(f64::NEG_INFINITY, f64::max);
        }
        let diff = v
            .iter()
            .zip(&next)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max);
        v = next;
        if diff < tol {
            break;
        }
    }
    v
}

// L(V) = 0.5 / N * ||V - T_beta(V)||^2 и её точный градиент dL/dV
pub fn soft_bellman_residual_and_grad(
    prob: &MinimaxProblem,
    v: &[f64],
    beta: f64,
) -> (f64, Vec<f64>) {
    let step = soft_bellman_step(prob, v, beta);
    let n = prob.n_states;
    let diff: Vec<f64> = v.iter().zip(&step.v_next).map(|(a, b)| a - b).collect();
    let loss = 0.5 * diff.iter().map(|d| d * d).sum::<f64>() / n as f64;

    let d_diff: Vec<f64> = diff.iter().map(|d| d / n as f64).collect();
    let mut grad = d_diff.clone();

    // grad[s'] -= sum_s J[s, s'] * d_diff[s]
    for s in 0..n {
        let ds = d_diff[s];
        for a in 0..prob.n_actions {
            let pa = step.pi_a[s][a];
            for w in 0..prob.n_scenarios {
                let ns = prob.next(s, a, w);
                grad[ns] -= prob.gamma * pa * step.p_w[s][a][w] * ds;
            }
        }
    }

    (loss, grad)
}

// Современная непрерывная сеть Хопфилда (Ramsauer et al., 2020): X — (d x M)
pub fn hopfield_energy(xi: &[f64], patterns: &Mat, beta: f64) -> f64 {
    let xt_xi: Vec<f64> = (0..patterns.cols)
        .map(|m| {
            (0..patterns.rows)
                .map(|i| patterns.get(i, m) * xi[i])
                .sum::<f64>()
        })
        .collect();
    -lse_max(&xt_xi, beta) + 0.5 * dot(xi, xi)
}

pub fn hopfield_update_step(xi: &[f64], patterns: &Mat, beta: f64) -> Vec<f64> {
    let scores: Vec<f64> = (0..patterns.cols)
        .map(|m| {
            beta * (0..patterns.rows)
                .map(|i| patterns.get(i, m) * xi[i])
                .sum::<f64>()
        })
        .collect();
    let weights = softmax_slice(&scores);
    let mut out = vec![0.0; patterns.rows];
    for i in 0..patterns.rows {
        for m in 0..patterns.cols {
            out[i] += patterns.get(i, m) * weights[m];
        }
    }
    out
}

pub fn scaled_dot_product_attention(q: &Mat, k: &Mat, v: &Mat, beta: f64) -> Mat {
    let mut scores = q.matmul(&k.transpose());
    for x in &mut scores.data {
        *x *= beta;
    }
    softmax_rows(&scores).matmul(v)
}
