// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

use std::ops::{Add, AddAssign};

use example::linear::Trait as LinearExampleTrait;
use example::nonlinear::Trait as NonlinearExampleTrait;
use example::Trait as ExampleTrait;
use example::vector::Trait as VectorTrait;
use weights::Trait as WeightsTrait;

use vectors::{Dot, AddAssignScaled};
use vectors::DenseVector;

impl<T> ExampleTrait for DenseVector<T> where T: Clone {}

impl<T> VectorTrait for DenseVector<T>
    where T: Clone + AddAssign<T> + From<f64> + Into<f64> + Default
{
}

impl<T> LinearExampleTrait for DenseVector<T>
    where T: Clone + Add<T, Output = T> + Into<f64>
{
    type Weights = DenseVector<f64>;
}

impl<T> NonlinearExampleTrait for DenseVector<T> where T: Clone {}

impl<'a, T> ExampleTrait for &'a DenseVector<T> where T: Clone {}

impl<'a, T> NonlinearExampleTrait for &'a DenseVector<T> where T: Clone {}

impl<T> WeightsTrait<DenseVector<T>> for DenseVector<f64>
    where T: Clone + Into<f64>
{
    #[cfg_attr(feature="flame_it", flame)]
    #[cfg_attr(feature="inline_it", inline)]
    fn apply_example(&mut self, example: &DenseVector<T>, factor: f64) {
        self.add_assign_scaled(example, factor)
    }

    #[cfg_attr(feature="flame_it", flame)]
    #[cfg_attr(feature="inline_it", inline)]
    fn apply_gradient(&mut self, gradient: &Self) {
        self.add_assign(gradient)
    }

    #[cfg_attr(feature="flame_it", flame)]
    #[cfg_attr(feature="inline_it", inline)]
    fn dot_product(&self, rhs: &DenseVector<T>) -> f64 {
        self.dot(rhs)
    }
}
