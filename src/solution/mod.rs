pub mod linear {
    // use example::vector::linear::weights::Trait as WeightsTrait;
    pub struct Solution<W> {
        pub bias: f64,
        pub weights: W,
    }
}

pub mod nonlinear {
    use std::collections::HashMap;
    pub struct Solution {
        pub bias: f64,
        pub alphas: (HashMap<usize, f64>, HashMap<usize, f64>),
    }
}
