//! The general computation model of this crate looks like this:
//!
//! ```plain
//!                           ╭────────────────────╮
//!                           │ Optimizer          │
//! ╭─────────╮   ╭───────╮   │    ╭───────────╮   │   ╭───────╮
//! │ Problem │ → │ Model │ → │ ╭→ │ Heuristic ├─╮ │ → │ Model │
//! ╰─────────╯   ╰───────╯   │ │  ╰───────────╯ │ │   ╰───────╯
//!                           │ │ Chosen Samples:│ │
//!                           │ │╭───────────────╯ │
//!                           │ ││ ╭───────────╮   │
//!                           │ │╰→│   Step    ├─╮ │
//!                           │ │  ╰───────────╯ │ │
//!                           │ │ Gradient Delta:│ │
//!                           │ │╭───────────────╯ │
//!                           │ ││ ╭───────────╮   │
//!                           │ │╰→│  Policy   ├─╮ │
//!                           │ │  ╰───────────╯ │ │
//!                           │ │ Updated Model: │ │
//!                           │ ╰────────────────╯ │
//!                           ╰────────────────────╯
//! ```

#[cfg(test)]
#[macro_use(expect)]
extern crate expectest;

#[cfg(test)]
extern crate hprof;

extern crate ordered_iter;
extern crate rand;

/// Vectors used for vector-based examples.
#[macro_use]
pub mod vector;
/// Caches used by nonlinear optimizers.
pub mod cache;
/// Examples used for training models.
///
/// [Vector](../vector/index.html) examples are the off-the-shelf choice when it
/// comes to Support Vector Machines, as their name might already hint at.
pub mod example;
/// Gradients determined by optimization steps.
pub mod gradient;
/// Heuristics used to speed up/influence optimization.
///
/// Heuristics are responsible for selecting the samples for a given optimization step.
/// As such a reasonably smart heuristics can often significantly reduce the time
/// required for training.
pub mod heuristic;
/// Identifiers used for referencing training examples.
pub mod identifier;
/// Kernels used by nonlinear models.
pub mod kernel;
/// Labels used for distinguishing between classes.
pub mod label;
/// Lagrange multipliers used by nonlinear models.
pub mod lagrange;
/// Models used to store problem solutions.
pub mod model;
/// Optimizers used for solving problems.
pub mod optimizer;
/// Policies used to influence optimization updates.
pub mod policy;
/// Problems used to produce models for.
pub mod problem;
/// Steps used for step-wise model optimization.
pub mod step;
/// Weights used by linear models.
pub mod weights;
