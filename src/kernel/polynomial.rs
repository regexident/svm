// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Polynomial kernel.

use crate::example::Example;

/// Polynomial kernel.
#[derive(Clone, PartialEq, Debug)]
pub struct PolynomialKernel {
    gamma: f64,
    degree: f64,
    coeff: f64,
}

impl PolynomialKernel {
    /// Creates new kernel with given parameters.
    pub fn new(gamma: f64, degree: f64, coeff: f64) -> Self {
        PolynomialKernel {
            gamma,
            degree,
            coeff,
        }
    }

    /// Returns kernel's `gamma` parameter
    pub fn get_gamma(&self) -> f64 {
        self.gamma
    }

    /// Returns kernel's `degree` parameter
    pub fn get_degree(&self) -> f64 {
        self.degree
    }

    /// Returns kernel's `coeff` parameter
    pub fn get_coeff(&self) -> f64 {
        self.coeff
    }
}

impl<E> super::Kernel<E> for PolynomialKernel
where
    E: Example<Scalar = f64>,
{
    fn eval(&self, lhs: &E, rhs: &E) -> f64 {
        (self.gamma * lhs.dot_product(rhs) + self.coeff).powf(self.degree)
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
        let kernel = PolynomialKernel::new(0.1, 0.2, 0.3);
        expect!(kernel.eval(&TestExample, &TestExample)).to(be_close_to(0.81));
    }
}
