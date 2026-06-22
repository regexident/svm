// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

// pub mod dense;
// pub mod sparse;

use std::ops::AddAssign;
use num_traits::MulAddAssign;
use vectors::{Dot, Vector};

use crate::example::linear::LinearExample;
use crate::example::nonlinear::NonlinearExample;
use crate::example::Example;
use crate::weights::Weights;

impl<T, V> Example for V
where
    T: Clone,
    V: Clone + Vector<Value = T> + for<'a> AddAssign<&'a V> + for<'a> MulAddAssign<T, &'a V> + Dot<Self, Output = T>,
{
    type Scalar = T;

    fn dot_product(&self, rhs: &Self) -> Self::Scalar {
        self.dot(rhs)
    }
}

impl<V> NonlinearExample for V where V: Example {}

impl<T, V> LinearExample for V
where
    T: Clone,
    V: Clone + Default + Vector<Value = T> + for<'a> AddAssign<&'a V> + for<'a> MulAddAssign<T, &'a V> + Dot<Self, Output = T>,
{
    type Weights = V;
}

impl<T, V> Weights<V> for V
where
    T: Clone,
    V: Clone + Default + Vector<Value = T> + for<'a> AddAssign<&'a V> + for<'a> MulAddAssign<T, &'a V> + Dot<Self, Output = T>,
{
    fn apply_example(&mut self, example: &Self, factor: T) {
        self.mul_add_assign(factor, example)
    }

    fn apply_gradient(&mut self, gradient: &Self) {
        self.add_assign(gradient)
    }

    fn dot_product(&self, rhs: &Self) -> T {
        self.dot(rhs)
    }
}
