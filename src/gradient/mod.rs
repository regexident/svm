// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Gradients determined by optimization steps.
//!
//! A gradient specifies the direction towards which the model, which is being optimized,
//! is to be changed within the vector-space, in case of a linear model, or kernel-space
//! in case of a non-linear model.

pub mod linear;
pub mod nonlinear;
