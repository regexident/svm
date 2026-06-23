// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Linear kernel.

use crate::example::Example;

/// Linear kernel.
#[derive(Clone, PartialEq, Default, Debug)]
pub struct LinearKernel {}

impl<E> super::Kernel<E> for LinearKernel
where
    E: Example<Scalar = f64>,
{
    fn eval(&self, lhs: &E, rhs: &E) -> f64 {
        lhs.dot_product(rhs)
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
        let kernel = LinearKernel::default();
        expect!(kernel.eval(&TestExample, &TestExample)).to(be_close_to(0.5));
    }
}
