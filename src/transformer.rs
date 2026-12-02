use crate::dp::{soft_bellman_residual_and_grad, solve_exact_bellman, MinimaxProblem};
use crate::math::{softmax_rows, Mat, Rng};
use crate::optim::Optimizer;

pub struct LayerCache {
    pub h_in: Mat,
    pub q: Mat,
    pub k: Mat,
    pub v: Mat,
    pub attn: Mat,
    pub h_mid: Mat,
    pub ff_act: Mat,
}

pub struct ForwardCache {
    pub x: Mat,
    pub bias: Mat,
    pub h0_act: Mat,
    pub layers: Vec<LayerCache>,
    pub h_final: Mat,
}

pub struct TrainHistory {
    pub loss: Vec<f64>,
    pub mae_exact: Vec<f64>,
}

// Веса разделяются между L слоями (weight-tied), что соответствует L шагам мягкого оператора Беллмана.
pub struct SoftDpTransformer {
    pub n_layers: usize,
    pub attn_beta: f64,
    pub w_in: Mat,
    pub b_in: Vec<f64>,
    pub w_q: Mat,
    pub w_k: Mat,
    pub w_v: Mat,
    pub w_o: Mat,
    pub alpha_bias: [f64; 1],
    pub w_ff1: Mat,
    pub b_ff1: Vec<f64>,
    pub w_ff2: Mat,
    pub b_ff2: Vec<f64>,
    pub w_out: Mat,
    pub b_out: [f64; 1],
}

impl SoftDpTransformer {
    pub fn new(in_dim: usize, d_model: usize, n_layers: usize, attn_beta: f64, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let s = 0.25;
        Self {
            n_layers,
            attn_beta: attn_beta / (d_model as f64).sqrt(),
            w_in: Mat::random_normal(in_dim, d_model, s, &mut rng),
            b_in: vec![0.0; d_model],
            w_q: Mat::random_normal(d_model, d_model, s, &mut rng),
            w_k: Mat::random_normal(d_model, d_model, s, &mut rng),
            w_v: Mat::random_normal(d_model, d_model, s, &mut rng),
            w_o: Mat::random_normal(d_model, d_model, s, &mut rng),
            alpha_bias: [1.0],
            w_ff1: Mat::random_normal(d_model, d_model, s, &mut rng),
            b_ff1: vec![0.0; d_model],
            w_ff2: Mat::random_normal(d_model, d_model, s, &mut rng),
            b_ff2: vec![0.0; d_model],
            w_out: Mat::random_normal(d_model, 1, s, &mut rng),
            b_out: [0.0],
        }
    }

    pub fn build_features_and_bias(prob: &MinimaxProblem) -> (Mat, Mat) {
        let n = prob.n_states;
        let denom = (n.saturating_sub(1)).max(1) as f64;
        let mut x = Mat::zeros(n, 5);

        for s in 0..n {
            let c_max_w: Vec<f64> = (0..prob.n_actions)
                .map(|a| {
                    (0..prob.n_scenarios)
                        .map(|w| prob.cost(s, a, w))
                        .fold(f64::NEG_INFINITY, f64::max)
                })
                .collect();
            let min_c = c_max_w.iter().copied().fold(f64::INFINITY, f64::min);
            let max_c = c_max_w.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mean_c = c_max_w.iter().sum::<f64>() / c_max_w.len() as f64;
            let var_c = c_max_w
                .iter()
                .map(|c| (c - mean_c).powi(2))
                .sum::<f64>()
                / c_max_w.len() as f64;

            x.set(s, 0, min_c);
            x.set(s, 1, mean_c);
            x.set(s, 2, max_c);
            x.set(s, 3, var_c.sqrt());
            x.set(s, 4, s as f64 / denom);
        }

        let mut bias = Mat::from_vec(n, n, vec![-2.0; n * n]);
        for s in 0..n {
            for a in 0..prob.n_actions {
                for w in 0..prob.n_scenarios {
                    let ns = prob.next(s, a, w);
                    let val = -prob.cost(s, a, w);
                    if val > bias.get(s, ns) {
                        bias.set(s, ns, val);
                    }
                }
            }
        }
        let mean_b = bias.data.iter().sum::<f64>() / bias.data.len() as f64;
        let std_b = (bias
            .data
            .iter()
            .map(|v| (v - mean_b).powi(2))
            .sum::<f64>()
            / bias.data.len() as f64)
            .sqrt()
            + 1e-8;
        for v in &mut bias.data {
            *v = (*v - mean_b) / std_b;
        }

        (x, bias)
    }

    pub fn forward(&self, x: &Mat, bias: &Mat) -> (Vec<f64>, ForwardCache) {
        let h0_act = x.matmul(&self.w_in).add_bias(&self.b_in).map(f64::tanh);
        let mut h = h0_act.clone();
        let mut layers = Vec::with_capacity(self.n_layers);

        for _ in 0..self.n_layers {
            let h_in = h;
            let q = h_in.matmul(&self.w_q);
            let k = h_in.matmul(&self.w_k);
            let v = h_in.matmul(&self.w_v);

            let mut scores = q.matmul(&k.transpose());
            for (s, b) in scores.data.iter_mut().zip(&bias.data) {
                *s = self.attn_beta * *s + self.alpha_bias[0] * *b;
            }
            let attn = softmax_rows(&scores);
            let attn_out = attn.matmul(&v).matmul(&self.w_o);
            let h_mid = h_in.add_scaled(&attn_out, 0.5);

            let ff_act = h_mid.matmul(&self.w_ff1).add_bias(&self.b_ff1).map(f64::tanh);
            let ff_out = ff_act.matmul(&self.w_ff2).add_bias(&self.b_ff2);
            h = h_mid.add_scaled(&ff_out, 0.5);

            layers.push(LayerCache {
                h_in,
                q,
                k,
                v,
                attn,
                h_mid,
                ff_act,
            });
        }

        let out_mat = h.matmul(&self.w_out).add_bias(&self.b_out);
        let v_hat = out_mat.data;
        let cache = ForwardCache {
            x: x.clone(),
            bias: bias.clone(),
            h0_act,
            layers,
            h_final: h,
        };
        (v_hat, cache)
    }

    pub fn backward(&self, dv_hat: &[f64], cache: &ForwardCache) -> Vec<Vec<f64>> {
        let mut gw_in = Mat::zeros(self.w_in.rows, self.w_in.cols);
        let mut gb_in = vec![0.0; self.b_in.len()];
        let mut gw_q = Mat::zeros(self.w_q.rows, self.w_q.cols);
        let mut gw_k = Mat::zeros(self.w_k.rows, self.w_k.cols);
        let mut gw_v = Mat::zeros(self.w_v.rows, self.w_v.cols);
        let mut gw_o = Mat::zeros(self.w_o.rows, self.w_o.cols);
        let mut galpha = vec![0.0];
        let mut gw_ff1 = Mat::zeros(self.w_ff1.rows, self.w_ff1.cols);
        let mut gb_ff1 = vec![0.0; self.b_ff1.len()];
        let mut gw_ff2 = Mat::zeros(self.w_ff2.rows, self.w_ff2.cols);
        let mut gb_ff2 = vec![0.0; self.b_ff2.len()];
        let mut gw_out = Mat::zeros(self.w_out.rows, self.w_out.cols);
        let mut gb_out = vec![0.0];

        let dout = Mat::from_vec(dv_hat.len(), 1, dv_hat.to_vec());
        gw_out.add_assign(&cache.h_final.transpose().matmul(&dout));
        gb_out[0] = dv_hat.iter().sum();
        let mut dh = dout.matmul(&self.w_out.transpose());

        for lc in cache.layers.iter().rev() {
            let dff_out = dh.map(|v| 0.5 * v);
            gw_ff2.add_assign(&lc.ff_act.transpose().matmul(&dff_out));
            for (dst, src) in gb_ff2.iter_mut().zip(dff_out.sum_cols()) {
                *dst += src;
            }
            let dff_act = dff_out.matmul(&self.w_ff2.transpose());
            let mut dff_pre = Mat::zeros(dff_act.rows, dff_act.cols);
            for i in 0..dff_pre.data.len() {
                let a = lc.ff_act.data[i];
                dff_pre.data[i] = dff_act.data[i] * (1.0 - a * a);
            }
            gw_ff1.add_assign(&lc.h_mid.transpose().matmul(&dff_pre));
            for (dst, src) in gb_ff1.iter_mut().zip(dff_pre.sum_cols()) {
                *dst += src;
            }
            let dh_mid = dh.add_scaled(&dff_pre.matmul(&self.w_ff1.transpose()), 1.0);

            let dattn_out = dh_mid.map(|v| 0.5 * v);
            let av = lc.attn.matmul(&lc.v);
            gw_o.add_assign(&av.transpose().matmul(&dattn_out));
            let dav = dattn_out.matmul(&self.w_o.transpose());
            let da = dav.matmul(&lc.v.transpose());
            let dv = lc.attn.transpose().matmul(&dav);

            // Градиент softmax по строкам
            let mut dscores = Mat::zeros(da.rows, da.cols);
            for r in 0..da.rows {
                let dot_row: f64 = da
                    .row(r)
                    .iter()
                    .zip(lc.attn.row(r))
                    .map(|(x, y)| x * y)
                    .sum();
                for c in 0..da.cols {
                    let a_rc = lc.attn.get(r, c);
                    let ds = a_rc * (da.get(r, c) - dot_row);
                    dscores.set(r, c, ds);
                    galpha[0] += ds * cache.bias.get(r, c);
                }
            }

            let dq = dscores.matmul(&lc.k).map(|v| self.attn_beta * v);
            let dk = dscores.transpose().matmul(&lc.q).map(|v| self.attn_beta * v);

            let hin_t = lc.h_in.transpose();
            gw_q.add_assign(&hin_t.matmul(&dq));
            gw_k.add_assign(&hin_t.matmul(&dk));
            gw_v.add_assign(&hin_t.matmul(&dv));

            let dq_h = dq.matmul(&self.w_q.transpose());
            let dk_h = dk.matmul(&self.w_k.transpose());
            let dv_h = dv.matmul(&self.w_v.transpose());
            dh = dh_mid
                .add_scaled(&dq_h, 1.0)
                .add_scaled(&dk_h, 1.0)
                .add_scaled(&dv_h, 1.0);
        }

        let mut dh0_pre = Mat::zeros(dh.rows, dh.cols);
        for i in 0..dh.data.len() {
            let a = cache.h0_act.data[i];
            dh0_pre.data[i] = dh.data[i] * (1.0 - a * a);
        }
        gw_in.add_assign(&cache.x.transpose().matmul(&dh0_pre));
        for (dst, src) in gb_in.iter_mut().zip(dh0_pre.sum_cols()) {
            *dst += src;
        }

        vec![
            gw_in.data,
            gb_in,
            gw_q.data,
            gw_k.data,
            gw_v.data,
            gw_o.data,
            galpha,
            gw_ff1.data,
            gb_ff1,
            gw_ff2.data,
            gb_ff2,
            gw_out.data,
            gb_out,
        ]
    }

    pub fn params_mut(&mut self) -> Vec<&mut [f64]> {
        vec![
            &mut self.w_in.data,
            &mut self.b_in,
            &mut self.w_q.data,
            &mut self.w_k.data,
            &mut self.w_v.data,
            &mut self.w_o.data,
            &mut self.alpha_bias,
            &mut self.w_ff1.data,
            &mut self.b_ff1,
            &mut self.w_ff2.data,
            &mut self.b_ff2,
            &mut self.w_out.data,
            &mut self.b_out,
        ]
    }

    pub fn train(
        &mut self,
        prob: &MinimaxProblem,
        beta: f64,
        steps: usize,
        optimizer: &mut dyn Optimizer,
    ) -> TrainHistory {
        let (x, bias) = Self::build_features_and_bias(prob);
        let (v_exact, _, _) = solve_exact_bellman(prob, 1e-10, 500);
        let mut loss_hist = Vec::with_capacity(steps);
        let mut mae_hist = Vec::with_capacity(steps);

        for _ in 0..steps {
            let (v_hat, cache) = self.forward(&x, &bias);
            let (loss, dv_hat) = soft_bellman_residual_and_grad(prob, &v_hat, beta);
            let mut grads = self.backward(&dv_hat, &cache);

            let gnorm: f64 = grads
                .iter()
                .flat_map(|g| g.iter())
                .map(|x| x * x)
                .sum::<f64>()
                .sqrt();
            if gnorm > 10.0 {
                let scale = 10.0 / gnorm;
                for g in &mut grads {
                    for v in g.iter_mut() {
                        *v *= scale;
                    }
                }
            }

            let grad_refs: Vec<&[f64]> = grads.iter().map(|g| g.as_slice()).collect();
            let mut param_refs = self.params_mut();
            optimizer.step(&mut param_refs, &grad_refs);

            let mae = v_hat
                .iter()
                .zip(&v_exact)
                .map(|(a, b)| (a - b).abs())
                .sum::<f64>()
                / v_exact.len() as f64;
            loss_hist.push(loss);
            mae_hist.push(mae);
        }

        TrainHistory {
            loss: loss_hist,
            mae_exact: mae_hist,
        }
    }
}
