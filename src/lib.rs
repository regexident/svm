#![cfg_attr(feature = "lint", allow(unstable_features))]
#![cfg_attr(feature = "lint", feature(plugin))]
#![cfg_attr(feature = "lint", plugin(clippy))]

#![feature(zero_one)]

#[cfg(test)]
#[macro_use(expect)]
extern crate expectest;

extern crate ordered_iter;
extern crate rand;

pub mod cache;
pub mod kernel;
pub mod label;

#[macro_use]
pub mod example;

pub mod example_set;
pub mod problem;
pub mod solver;
pub mod model;
