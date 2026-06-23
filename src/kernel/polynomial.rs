// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Polynomial kernel.

use example::Trait as ExampleTrait;
use kernel::Trait as KernelTrait;

/// Polynomial kernel.
#[derive(Clone, PartialEq, Debug)]
pub struct Kernel {
    gamma: f64,
    degree: f64,
    coeff: f64,
}

impl Kernel {
    /// Creates new kernel with given parameters.
    #[cfg_attr(feature = "inline_it", inline)]
    pub fn new(gamma: f64, degree: f64, coeff: f64) -> Self {
        Kernel {
            gamma: gamma,
            degree: degree,
            coeff: coeff,
        }
    }

    /// Returns kernel's `gamma` parameter
    #[cfg_attr(feature = "inline_it", inline)]
    pub fn get_gamma(&self) -> f64 {
        self.gamma
    }

    /// Returns kernel's `degree` parameter
    #[cfg_attr(feature = "inline_it", inline)]
    pub fn get_degree(&self) -> f64 {
        self.degree
    }

    /// Returns kernel's `coeff` parameter
    #[cfg_attr(feature = "inline_it", inline)]
    pub fn get_coeff(&self) -> f64 {
        self.coeff
    }
}

impl<E> KernelTrait<E> for Kernel
where
    E: ExampleTrait<Scalar = f64>,
{
    #[cfg_attr(feature = "inline_it", inline)]
    fn eval(&self, lhs: &E, rhs: &E) -> f64 {
        (self.gamma * lhs.dot_product(rhs) + self.coeff).powf(self.degree)
    }
}

#[cfg(test)]
mod test {
    use expectest::prelude::*;

    use example::Trait as ExampleTrait;
    use kernel::Trait as KernelTrait;

    use super::*;

    #[derive(Clone, Default)]
    struct TestExample;

    impl ExampleTrait for TestExample {
        type Scalar = f64;

        fn dot_product(&self, _: &TestExample) -> f64 {
            0.5
        }
    }

    #[test]
    fn eval() {
        let kernel = Kernel::new(0.1, 0.2, 0.3);
        expect!(kernel.eval(&TestExample, &TestExample)).to(be_close_to(0.81));
    }
}
