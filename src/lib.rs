#[cfg(test)]
#[macro_use(expect)]
extern crate expectest;

#[cfg(test)]
extern crate hprof;

extern crate itertools;
extern crate ordered_iter;
extern crate rand;

#[macro_use]
pub mod vector;

pub mod cache;
pub mod kernel;
pub mod label;
pub mod example;
pub mod weights;
pub mod problem;
pub mod optimizer;
pub mod model;
pub mod gradient;
pub mod heuristic;
pub mod policy;
pub mod step;
pub mod error;
pub mod identifier;
