pub use kernel::Trait as KernelTrait;
pub use example::vector::nonlinear::Trait as NonLinearVectorExampleTrait;

#[derive(Clone, PartialEq, Debug)]
pub struct Kernel {
    gamma: f64,
    degree: f64,
    coeff: f64,
}

impl Kernel {
    pub fn new(gamma: f64, degree: f64, coeff: f64) -> Self {
        Kernel {
            gamma: gamma,
            degree: degree,
            coeff: coeff,
        }
    }
}

impl<E> KernelTrait<E> for Kernel where E: NonLinearVectorExampleTrait
{
    fn eval(&self, lhs: &E, rhs: &E) -> f64 {
        (self.gamma * lhs.dot(rhs) + self.coeff).powf(self.degree)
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
        let kernel = Kernel::new(0.1, 0.2, 0.3);
        expect!(kernel.eval(&TestExample, &TestExample)).to(be_close_to(0.81));
    }
}
