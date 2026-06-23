use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Error {
    ZeroC,
    NegativeC,
    ZeroTolerance,
    NegativeTolerance,
    ZeroBatchSize,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::ZeroC => write!(f, "c must be greater than 0"),
            Error::NegativeC => write!(f, "c must be positive"),
            Error::ZeroTolerance => write!(f, "tolerance must be greater than 0"),
            Error::NegativeTolerance => write!(f, "tolerance must be positive"),
            Error::ZeroBatchSize => write!(f, "batch_size must be greater than 0"),
        }
    }
}

impl std::error::Error for Error {}

pub mod linear {
    #[derive(Debug, Clone, Copy)]
    pub struct Parameters {
        pub(crate) batch_size: usize,
        pub(crate) c: f64,
        pub(crate) tolerance: f64,
    }

    impl Parameters {
        pub fn new(batch_size: usize, c: f64, tolerance: f64) -> Result<Self, super::Error> {
            if c < 0.0 {
                return Err(super::Error::NegativeC);
            }
            if c == 0.0 {
                return Err(super::Error::ZeroC);
            }
            if tolerance < 0.0 {
                return Err(super::Error::NegativeTolerance);
            }
            if tolerance == 0.0 {
                return Err(super::Error::ZeroTolerance);
            }
            if batch_size == 0 {
                return Err(super::Error::ZeroBatchSize);
            }
            Ok(Parameters {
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
    pub struct Parameters {
        pub(crate) batch_size: usize,
        pub(crate) c: f64,
        pub(crate) tolerance: f64,
    }

    impl Parameters {
        pub fn new(batch_size: usize, c: f64, tolerance: f64) -> Result<Self, super::Error> {
            if c < 0.0 {
                return Err(super::Error::NegativeC);
            }
            if c == 0.0 {
                return Err(super::Error::ZeroC);
            }
            if tolerance < 0.0 {
                return Err(super::Error::NegativeTolerance);
            }
            if tolerance == 0.0 {
                return Err(super::Error::ZeroTolerance);
            }
            if batch_size == 0 {
                return Err(super::Error::ZeroBatchSize);
            }
            Ok(Parameters {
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
