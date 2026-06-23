use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ParametersError {
    ZeroC,
    NegativeC,
    ZeroTolerance,
    NegativeTolerance,
    ZeroBatchSize,
}

impl fmt::Display for ParametersError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ParametersError::ZeroC => write!(f, "c must be greater than 0"),
            ParametersError::NegativeC => write!(f, "c must be positive"),
            ParametersError::ZeroTolerance => write!(f, "tolerance must be greater than 0"),
            ParametersError::NegativeTolerance => write!(f, "tolerance must be positive"),
            ParametersError::ZeroBatchSize => write!(f, "batch_size must be greater than 0"),
        }
    }
}

impl std::error::Error for ParametersError {}

pub mod linear {
    #[derive(Debug, Clone, Copy)]
    pub struct LinearParameters {
        pub(crate) batch_size: usize,
        pub(crate) c: f64,
        pub(crate) tolerance: f64,
    }

    impl LinearParameters {
        pub fn new(
            batch_size: usize,
            c: f64,
            tolerance: f64,
        ) -> Result<Self, super::ParametersError> {
            if c < 0.0 {
                return Err(super::ParametersError::NegativeC);
            }
            if c == 0.0 {
                return Err(super::ParametersError::ZeroC);
            }
            if tolerance < 0.0 {
                return Err(super::ParametersError::NegativeTolerance);
            }
            if tolerance == 0.0 {
                return Err(super::ParametersError::ZeroTolerance);
            }
            if batch_size == 0 {
                return Err(super::ParametersError::ZeroBatchSize);
            }
            Ok(LinearParameters {
                batch_size,
                c,
                tolerance,
            })
        }

        pub fn batch_size(&self) -> usize {
            self.batch_size
        }
        pub fn c(&self) -> f64 {
            self.c
        }
        pub fn tolerance(&self) -> f64 {
            self.tolerance
        }
    }
}

pub mod nonlinear {
    #[derive(Debug, Clone, Copy)]
    pub struct NonlinearParameters {
        pub(crate) batch_size: usize,
        pub(crate) c: f64,
        pub(crate) tolerance: f64,
    }

    impl NonlinearParameters {
        pub fn new(
            batch_size: usize,
            c: f64,
            tolerance: f64,
        ) -> Result<Self, super::ParametersError> {
            if c < 0.0 {
                return Err(super::ParametersError::NegativeC);
            }
            if c == 0.0 {
                return Err(super::ParametersError::ZeroC);
            }
            if tolerance < 0.0 {
                return Err(super::ParametersError::NegativeTolerance);
            }
            if tolerance == 0.0 {
                return Err(super::ParametersError::ZeroTolerance);
            }
            if batch_size == 0 {
                return Err(super::ParametersError::ZeroBatchSize);
            }
            Ok(NonlinearParameters {
                batch_size,
                c,
                tolerance,
            })
        }

        pub fn batch_size(&self) -> usize {
            self.batch_size
        }
        pub fn c(&self) -> f64 {
            self.c
        }
        pub fn tolerance(&self) -> f64 {
            self.tolerance
        }
    }
}
