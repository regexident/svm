use std::collections::HashMap;

pub struct Solution {
    pub bias: f64,
    pub alphas: (HashMap<usize, f64>, HashMap<usize, f64>),
}
