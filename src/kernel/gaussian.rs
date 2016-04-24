pub use kernel::Trait as KernelTrait;
pub use vector::Trait as VectorTrait;

#[derive(Clone, PartialEq, Debug)]
pub struct Kernel {
    gamma: f64,
}

impl Kernel {
    #[inline]
    pub fn new(gamma: f64) -> Self {
        Kernel { gamma: gamma }
    }
}

impl<E> KernelTrait<E> for Kernel
    where E: VectorTrait
{
    #[inline]
    fn eval(&self, lhs: &E, rhs: &E) -> f64 {
        ((0.0 - self.gamma) * (lhs.dot(lhs) + rhs.dot(rhs) - 2.0 * lhs.dot(rhs))).exp()
    }
}

#[cfg(test)]
mod test {
    use expectest::prelude::*;

    pub use example::Trait as ExampleTrait;
    pub use vector::{AddScaled, Dot};

    use super::*;

    #[derive(Clone)]
    struct TestExample;

    impl ExampleTrait for TestExample {}

    impl VectorTrait for TestExample {}

    impl Default for TestExample {
        fn default() -> Self {
            TestExample
        }
    }

    impl<'b> AddScaled<&'b TestExample, f64> for TestExample {
        type Output = Self;
        fn add_scaled(self, _: &'b TestExample, _: f64) -> Self {
            self
        }
    }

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
