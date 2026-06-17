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
//! With the minimal corresponding code looking something like this:
//!
//! ```no_run
//! # #[macro_use(dense_vec)]
//! # extern crate suvema;
//! # extern crate vectors;
//! #
//! # fn main() {
//! #
//! # use std::iter::FromIterator;
//! #
//! # use vectors::dense::heap::DenseVector;
//! #
//! # use suvema::model::binary::Trait as ModelTrait;
//! # use suvema::optimizer::linear::Trait;
//! #
//! # use suvema::heuristic::linear::random::Heuristic;
//! # use suvema::label::binary::Label;
//! # use suvema::model::binary::linear::borrowed::Model;
//! # use suvema::optimizer::linear::perceptron::Optimizer;
//! # use suvema::parameters::linear::Parameters;
//! # use suvema::policy::linear::simple::Policy;
//! # use suvema::problem::binary::owned::Problem;
//! # use suvema::step::linear::perceptron::Step;
//! #
//! let mut optimizer = Optimizer::new(
//!     Heuristic::default(),
//!     Step::default(),
//!     Policy::default()
//! );
//!
//! let problem = Problem::new(
//!     (Label::Positive, vec![
//!         dense_vec![1.0, 1.0],
//!     ]),
//!     (Label::Negative, vec![
//!         dense_vec![0.0, 0.0],
//!         dense_vec![0.0, 1.0],
//!         dense_vec![1.0, 0.0],
//!     ])
//! );
//!
//! let model = optimizer.optimize(
//!     Model::default(&problem),
//!     Parameters::default()
//! );
//! # }
//! ```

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

extern crate num_traits;
extern crate ordered_iter;
extern crate rand;

extern crate vectors;

pub mod cache;
pub mod example;
pub mod gradient;
pub mod heuristic;
pub mod identifier;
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
