use std::marker::PhantomData;

pub use kernel::Kernel as KernelTrait;
pub use example::Example as ExampleTrait;
pub use example::nonlinear::Example as NonLinearExampleTrait;

#[derive(Clone, PartialEq)]
pub struct Kernel<E>
where E: ExampleTrait {
    gamma: f64,
    phantom: PhantomData<E>,
}

impl<E> Kernel<E>
where E: ExampleTrait {
    pub fn new(gamma: f64) -> Self {
        Kernel {
            gamma: gamma,
            phantom: PhantomData,
        }
    }
}

impl<E> KernelTrait<E> for Kernel<E>
where E: NonLinearExampleTrait {
    fn eval(&self, lhs: &E, rhs: &E) -> f64 {
        ((0.0 - self.gamma) * (lhs.dot(lhs) + rhs.dot(rhs) - 2.0 * lhs.dot(rhs))).exp()
    }
}

#[cfg(test)]
mod test {
    use expectest::prelude::*;

    use super::*;

    #[derive(Clone)]
    struct TestExample;

    impl ExampleTrait for TestExample {}

    impl NonLinearExampleTrait for TestExample {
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
