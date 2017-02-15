//! Heuristics used to speed up/influence optimization.
//!
//! Heuristics are responsible for selecting the samples for a given optimization step.
//! As such a reasonably smart heuristic can often significantly reduce the time
//! required for optimizing a given model.

pub mod linear;
pub mod nonlinear;
