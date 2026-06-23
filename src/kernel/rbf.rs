// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Radial Basis Function kernel.

use crate::example::Example;

/// Implementation of Radial Basis Function (RBF) kernel.
///
/// Note: The RBF is sometimes also called a "Gaussian Kernel".
#[derive(Clone, PartialEq, Debug)]
pub struct RbfKernel {
    gamma: f64,
}

impl RbfKernel {
    /// Creates new kernel with given parameters.
    pub fn new(sigma: f64) -> Self {
        RbfKernel {
            gamma: 1.0 / (2.0 * sigma * sigma),
        }
    }

    /// Returns kernel's `gamma` parameter
    pub fn get_gamma(&self) -> f64 {
        self.gamma
    }

    /// Returns kernel's `sigma` parameter
    pub fn get_sigma(&self) -> f64 {
        (1.0 / (2.0 * self.gamma)).sqrt()
    }
}

impl<E> super::Kernel<E> for RbfKernel
where
    E: Example<Scalar = f64>,
{
    fn eval(&self, lhs: &E, rhs: &E) -> f64 {
        let lhs_norm = lhs.dot_product(lhs);
        let rhs_norm = rhs.dot_product(rhs);
        let cross = lhs.dot_product(rhs);
        (-self.gamma * (lhs_norm + rhs_norm - 2.0 * cross)).exp()
    }
}

#[cfg(test)]
mod test {
    use expectest::prelude::*;

    use crate::example::Example;

    use super::*;
    use crate::kernel::Kernel as _;

    #[derive(Clone, Default)]
    struct TestExample;

    impl Example for TestExample {
        type Scalar = f64;

        fn dot_product(&self, _: &TestExample) -> f64 {
            0.5
        }
    }

    #[test]
    fn eval() {
        let kernel = RbfKernel::new(0.5);
        expect!(kernel.eval(&TestExample, &TestExample)).to(be_close_to(1.0));
    }
}
