//! Optimizers used for solving problems.
//!
//! This crate supports optimization of both linear and non-linear SVM models.
//!
//! - Linear optimizers are implemented based on the Gradient Descent (GD) Perceptron algorithm.
//! - Non-linear optimizers are implemented based on the Sequential Minimal Optimization (SMO)
//! algorithm.

pub mod linear;
pub mod nonlinear;
