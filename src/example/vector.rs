// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

// pub mod dense;
// pub mod sparse;

use vectors::{Dot, Vector, VectorAssignOps};

use example::linear::Trait as LinearExampleTrait;
use example::nonlinear::Trait as NonlinearExampleTrait;
use example::Trait as ExampleTrait;
use weights::Trait as WeightsTrait;

impl<T, V> ExampleTrait for V
where
    T: Clone,
    V: Clone + Vector<Scalar = T> + for<'a> VectorAssignOps<T, &'a V> + Dot<Self, Output = T>,
{
    type Scalar = T;

    fn dot_product(&self, rhs: &Self) -> Self::Scalar {
        self.dot(rhs)
    }
}

impl<V> NonlinearExampleTrait for V where V: ExampleTrait {}

impl<T, V> LinearExampleTrait for V
where
    T: Clone,
    V: Clone + Default + Vector<Scalar = T> + for<'a> VectorAssignOps<T, &'a V> + Dot<Self, Output = T>,
{
    type Weights = V;
}

impl<T, V> WeightsTrait<V> for V
where
    T: Clone,
    V: Clone + Default + Vector<Scalar = T> + for<'a> VectorAssignOps<T, &'a V> + Dot<Self, Output = T>,
{
    #[cfg_attr(feature = "inline_it", inline)]
    fn apply_example(&mut self, example: &Self, factor: T) {
        self.mul_add_assign(factor, example)
    }

    #[cfg_attr(feature = "inline_it", inline)]
    fn apply_gradient(&mut self, gradient: &Self) {
        self.add_assign(gradient)
    }

    #[cfg_attr(feature = "inline_it", inline)]
    fn dot_product(&self, rhs: &Self) -> T {
        self.dot(rhs)
    }
}
