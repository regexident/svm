// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Radial Basis Function kernel.

use kernel::Trait as KernelTrait;
use example::vector::Trait as VectorTrait;

/// Implementation of Radial Basis Function (RBF) kernel.
///
/// Note: The RBF is sometimes also called a "Gaussian Kernel".
#[derive(Clone, PartialEq, Debug)]
pub struct Kernel {
    gamma: f64,
}

impl Kernel {
    /// Creates new kernel with given parameters.
    #[cfg_attr(feature="inline_it", inline)]
    pub fn new(sigma: f64) -> Self {
        Kernel { gamma: 1.0 / (2.0 * sigma * sigma) }
    }

    /// Returns kernel's `gamma` parameter
    #[cfg_attr(feature="inline_it", inline)]
    pub fn get_gamma(&self) -> f64 {
        self.gamma
    }

    /// Returns kernel's `sigma` parameter
    #[cfg_attr(feature="inline_it", inline)]
    pub fn get_sigma(&self) -> f64 {
        (1.0 / (2.0 * self.gamma)).sqrt()
    }
}

impl<E> KernelTrait<E> for Kernel
    where E: VectorTrait
{
    #[cfg_attr(feature="flame_it", flame)]
    #[cfg_attr(feature="inline_it", inline)]
    fn eval(&self, lhs: &E, rhs: &E) -> f64 {
        (-self.gamma * (lhs.dot(lhs) + rhs.dot(rhs) - 2.0 * lhs.dot(rhs))).exp()
    }
}

#[cfg(test)]
mod test {
    use expectest::prelude::*;

    use example::Trait as ExampleTrait;
    use kernel::Trait as KernelTrait;
    use vectors::Dot;
    use example::vector::Trait as VectorTrait;

    use super::*;

    #[derive(Clone, Default)]
    struct TestExample;

    impl ExampleTrait for TestExample {}

    impl VectorTrait for TestExample {}

    impl<'b> Dot<&'b TestExample> for TestExample {
        fn dot(&self, _: &'b TestExample) -> f64 {
            0.5
        }
    }

    #[test]
    fn eval() {
        let kernel = Kernel::new(0.5);
        expect!(kernel.eval(&TestExample, &TestExample)).to(be_close_to(1.0));
    }
}
