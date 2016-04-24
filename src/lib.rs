#![cfg_attr(feature = "lint", allow(unstable_features))]
#![cfg_attr(feature = "lint", feature(plugin))]
#![cfg_attr(feature = "lint", plugin(clippy))]
#![cfg_attr(feature = "lint", plugin(herbie_lint))]

#![feature(zero_one)]

#[cfg(test)]
#[macro_use(expect)]
extern crate expectest;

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
pub mod solver;
pub mod model;
pub mod gradient;
pub mod heuristic;
