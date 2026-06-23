// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

// pub mod dense;
// pub mod sparse;

use num_traits::{MulAddAssign, Num};
use std::ops::AddAssign;
use vectors::{Dot, Vector};

use crate::example::Example;
use crate::example::linear::LinearExample;
use crate::example::nonlinear::NonlinearExample;
use crate::weights::Weights;

impl<T, V> Example for V
where
    T: Clone,
    V: Clone
        + Vector<Value = T>
        + for<'a> AddAssign<&'a V>
        + for<'a> MulAddAssign<T, &'a V>
        + Dot<Self, Output = T>,
{
    type Scalar = T;

    fn dot_product(&self, rhs: &Self) -> Self::Scalar {
        self.dot(rhs)
    }
}

impl<V> NonlinearExample for V where V: Example {}

impl<T, V> LinearExample for V
where
    T: Clone + Num,
    V: Clone
        + Default
        + Vector<Value = T>
        + for<'a> AddAssign<&'a V>
        + for<'a> MulAddAssign<T, &'a V>
        + Dot<Self, Output = T>,
{
    type Weights = V;
}

impl<T, V> Weights<V> for V
where
    T: Clone + Num,
    V: Clone
        + Default
        + Vector<Value = T>
        + for<'a> AddAssign<&'a V>
        + for<'a> MulAddAssign<T, &'a V>
        + Dot<Self, Output = T>,
{
    fn apply_example(&mut self, example: &Self, factor: T) {
        if self.is_empty() && !example.is_empty() {
            *self = example.clone();
            self.mul_add_assign(factor - T::one(), example);
        } else if !self.is_empty() {
            let mut scaled = example.clone();
            scaled.mul_add_assign(factor - T::one(), example);
            self.mul_add_assign(T::one(), &scaled);
        }
    }

    fn apply_gradient(&mut self, gradient: &Self) {
        if gradient.is_empty() {
            return;
        }
        if self.is_empty() {
            *self = gradient.clone();
        } else {
            self.add_assign(gradient)
        }
    }

    fn dot_product(&self, rhs: &Self) -> T {
        if self.is_empty() || rhs.is_empty() {
            T::zero()
        } else {
            self.dot(rhs)
        }
    }
}
