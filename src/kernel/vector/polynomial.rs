pub use kernel::Trait as KernelTrait;
pub use example::vector::Trait as VectorExampleTrait;

#[derive(Clone, PartialEq, Debug)]
pub struct Kernel {
    gamma: f64,
    degree: f64,
    coeff: f64,
}

impl Kernel {
    #[inline]
    pub fn new(gamma: f64, degree: f64, coeff: f64) -> Self {
        Kernel {
            gamma: gamma,
            degree: degree,
            coeff: coeff,
        }
    }
}

impl<E> KernelTrait<E> for Kernel
    where E: VectorExampleTrait
{
    #[inline]
    fn eval(&self, lhs: &E, rhs: &E) -> f64 {
        (self.gamma * lhs.dot(rhs) + self.coeff).powf(self.degree)
    }
}

#[cfg(test)]
mod test {
    use expectest::prelude::*;

    pub use example::Trait as ExampleTrait;
    pub use example::vector::{AddScaled, Dot};

    use super::*;

    #[derive(Clone)]
    struct TestExample;

    impl ExampleTrait for TestExample {}

    impl VectorExampleTrait for TestExample {}

    impl Default for TestExample {
        fn default() -> Self {
            TestExample
        }
    }

    impl AddScaled<TestExample, f64> for TestExample {
        type Output = Self;
        fn add_scaled(self, _: &Self, _: f64) -> Self {
            self
        }
    }

    impl Dot<TestExample> for TestExample {
        fn dot(&self, _: &TestExample) -> f64 {
            0.5
        }
    }

    #[test]
    fn eval() {
        let kernel = Kernel::new(0.1, 0.2, 0.3);
        expect!(kernel.eval(&TestExample, &TestExample)).to(be_close_to(0.81));
    }
}
