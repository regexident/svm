// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Kernels used by nonlinear models.

pub mod linear;
pub mod polynomial;
pub mod rbf;
pub mod sigmoid;

use crate::example::Trait as ExampleTrait;

/// A trait for kernels.
/// FIXME: Add description of rules for kernels.
pub trait Trait<E>: Clone
where
    E: ExampleTrait,
{
    fn eval(&self, lhs: &E, rhs: &E) -> f64;
}
