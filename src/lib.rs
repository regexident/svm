#![cfg_attr(feature = "dev", allow(unstable_features))]
#![cfg_attr(feature = "dev", feature(plugin))]
#![cfg_attr(feature = "dev", plugin(clippy))]

#![feature(zero_one)]

#[cfg(test)]
#[macro_use(expect)]
extern crate expectest;

pub mod cache;
pub mod model;
pub mod kernel;
pub mod label;
pub mod example;
pub mod solver;
