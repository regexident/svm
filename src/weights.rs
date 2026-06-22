// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Weights used by linear models.

use crate::example::Example;

/// A trait for linear model weights.
pub trait Weights<E>: Clone + Default
where
    E: Example,
{
    fn apply_example(&mut self, example: &E, factor: E::Scalar);
    fn apply_gradient(&mut self, gradient: &Self);
    fn dot_product(&self, rhs: &E) -> <E as Example>::Scalar;
}
