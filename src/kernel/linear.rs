// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Linear kernel.

use example::Trait as ExampleTrait;
use kernel::Trait as KernelTrait;

/// Linear kernel.
#[derive(Clone, PartialEq, Default, Debug)]
pub struct Kernel {}

impl<E> KernelTrait<E> for Kernel
where
    E: ExampleTrait<Scalar = f64>,
{
    #[cfg_attr(feature = "inline_it", inline)]
    fn eval(&self, lhs: &E, rhs: &E) -> f64 {
        lhs.dot_product(rhs)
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
        let kernel = Kernel::default();
        expect!(kernel.eval(&TestExample, &TestExample)).to(be_close_to(0.5));
    }
}
