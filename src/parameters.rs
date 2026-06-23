pub mod linear {
    pub struct Parameters {
        pub batch_size: usize,
        pub c: f64,
        pub tolerance: f64,
    }
}

pub mod nonlinear {
    #[derive(Debug, Clone, Copy)]
    pub struct Parameters {
        pub c: f64,
        pub tolerance: f64,
    }
}
