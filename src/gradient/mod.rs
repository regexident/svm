//! Gradients determined by optimization steps.
//!
//! A gradient specifies the direction towards which the model, which is being optimized,
//! is to be changed within the vector-space, in case of a linear model, or kernel-space
//! in case of a non-linear model.

pub mod linear;
pub mod nonlinear;
