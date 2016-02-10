pub use kernel::Trait as KernelTrait;
pub use example::vector::nonlinear::Trait as NonLinearVectorExampleTrait;

#[derive(Clone, PartialEq)]
pub struct Kernel {
    gamma: f64,
}

impl Kernel {
    pub fn new(gamma: f64) -> Self {
        Kernel {
            gamma: gamma,
        }
    }
}

impl<E> KernelTrait<E> for Kernel
where E: NonLinearVectorExampleTrait {
    fn eval(&self, lhs: &E, rhs: &E) -> f64 {
        ((0.0 - self.gamma) * (lhs.dot(lhs) + rhs.dot(rhs) - 2.0 * lhs.dot(rhs))).exp()
    }
}

#[cfg(test)]
mod test {
    use expectest::prelude::*;

    pub use example::Trait as ExampleTrait;
    pub use example::vector::Trait as VectorExampleTrait;
    
    use super::*;

    #[derive(Clone)]
    struct TestExample;

    impl ExampleTrait for TestExample {}

    impl VectorExampleTrait for TestExample {}

    impl NonLinearVectorExampleTrait for TestExample {
        fn dot(&self, _: &Self) -> f64 {
            0.5
        }
    }

    #[test]
    fn eval() {
        let kernel = Kernel::new(0.5);
        expect!(kernel.eval(&TestExample, &TestExample)).to(be_close_to(1.0));
    }
}
