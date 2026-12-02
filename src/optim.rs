use std::collections::VecDeque;

pub trait Optimizer {
    fn step(&mut self, params: &mut [&mut [f64]], grads: &[&[f64]]);
}

pub struct StandardGd {
    pub lr: f64,
}

impl StandardGd {
    pub fn new(lr: f64) -> Self {
        Self { lr }
    }
}

impl Optimizer for StandardGd {
    fn step(&mut self, params: &mut [&mut [f64]], grads: &[&[f64]]) {
        for (p, g) in params.iter_mut().zip(grads.iter()) {
            for (pi, gi) in p.iter_mut().zip(g.iter()) {
                *pi -= self.lr * gi;
            }
        }
    }
}

// Метод свёрточного градиентного спуска Есаулова (2025):
// скользящая 1D-свёртка по окну истории градиентов с нормированным ядром.
pub struct EsaulovCgd {
    pub lr: f64,
    kernel_size: usize,
    kernel: Vec<f64>,
    history: Vec<VecDeque<Vec<f64>>>,
}

impl EsaulovCgd {
    pub fn new(lr: f64, kernel_size: usize, sigma: f64) -> Self {
        assert!(kernel_size >= 1);
        let raw: Vec<f64> = (0..kernel_size)
            .map(|i| (-0.5 * (i as f64 / sigma).powi(2)).exp())
            .collect();
        let sum: f64 = raw.iter().sum();
        let kernel = raw.into_iter().map(|v| v / sum).collect();
        Self {
            lr,
            kernel_size,
            kernel,
            history: Vec::new(),
        }
    }
}

impl Optimizer for EsaulovCgd {
    fn step(&mut self, params: &mut [&mut [f64]], grads: &[&[f64]]) {
        if self.history.is_empty() {
            self.history = (0..params.len())
                .map(|_| VecDeque::with_capacity(self.kernel_size + 1))
                .collect();
        }
        for (idx, (p, g)) in params.iter_mut().zip(grads.iter()).enumerate() {
            let buf = &mut self.history[idx];
            buf.push_front(g.to_vec());
            if buf.len() > self.kernel_size {
                buf.pop_back();
            }
            let active_sum: f64 = self.kernel[..buf.len()].iter().sum();
            for j in 0..p.len() {
                let mut g_conv = 0.0;
                for (k, hist_g) in buf.iter().enumerate() {
                    g_conv += (self.kernel[k] / active_sum) * hist_g[j];
                }
                p[j] -= self.lr * g_conv;
            }
        }
    }
}
