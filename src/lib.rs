#![cfg_attr(feature = "dev", allow(unstable_features))]
#![cfg_attr(feature = "dev", feature(plugin))]
#![cfg_attr(feature = "dev", plugin(clippy))]

#[cfg(test)]
#[macro_use(expect)]
extern crate expectest;

pub mod cache;
pub mod kernel;
pub mod label;
pub mod example;
pub mod problem;
pub mod solution;
