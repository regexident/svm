// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! #
//!
//! The general computation model of this crate looks like this:
//!
//! ```plain
//!                           ╭────────────────────╮
//!                           │ Optimizer          │
//! ╭─────────╮   ╭───────╮   │    ╭───────────╮   │   ╭───────╮
//! │ Problem │ → │ Model │ → │ ╭→ │ Heuristic ├─╮ │ → │ Model │
//! ╰─────────╯   ╰───────╯   │ │  ╰───────────╯ │ │   ╰───────╯
//!          ╭────────────╮   │ │       Samples: │ │
//!          │ Parameters │ → │ │╭───────────────╯ │
//!          ╰────────────╯   │ ││ ╭───────────╮   │
//!                           │ │╰→│ Step      ├─╮ │
//!                           │ │  ╰───────────╯ │ │
//!                           │ │      Gradient: │ │
//!                           │ │╭───────────────╯ │
//!                           │ ││ ╭───────────╮   │
//!                           │ │╰→│ Policy    ├─╮ │
//!                           │ │  ╰───────────╯ │ │
//!                           │ │ Updated Model: │ │
//!                           │ ╰────────────────╯ │
//!                           ╰────────────────────╯
//! ```
//!


/// Helper macro to create dense vectors for tests and examples
#[macro_export]
macro_rules! dense_vec {
    ($($elem:expr),*$(,)?) => {{
        use vectors::dense::heap::DenseVector;
        use std::iter::FromIterator;
        DenseVector::from_iter(vec![$($elem),*])
    }};
}

#[cfg(test)]
#[macro_use(expect)]
extern crate expectest;

pub mod cache;
pub mod example;
pub mod gradient;
pub mod heuristic;
pub mod kernel;
pub mod label;
pub mod lagrange;
pub mod model;
pub mod optimizer;
pub mod parameters;
pub mod policy;
pub mod problem;
pub mod sampler;
pub mod step;
pub mod svc;
pub mod topic;
pub mod weights;
