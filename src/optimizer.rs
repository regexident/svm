// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Optimizers used for solving problems.
//!
//! This crate supports optimization of both linear and non-linear SVM models.
//!
//! - Linear optimizers are implemented based on the Gradient Descent (GD) Perceptron algorithm.
//! - Non-linear optimizers are implemented based on the Sequential Minimal Optimization (SMO)
//!   algorithm.

pub mod linear;
pub mod multi;
pub mod nonlinear;
