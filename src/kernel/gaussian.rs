pub use kernel::Kernel as KernelTrait;
pub use example::Example as ExampleTrait;

#[derive(Clone, PartialEq)]
pub struct Kernel {
    gamma: f64
}

impl Kernel {
    pub fn new(gamma: f64) -> Kernel {
        Kernel {
            gamma: gamma
        }
    }
}

impl KernelTrait for Kernel {
    fn eval<E: ExampleTrait>(&self, lhs: &E, rhs: &E) -> f64 {
        ((0.0 - self.gamma) * (lhs.dot(lhs) + rhs.dot(rhs) - 2.0 * lhs.dot(rhs))).exp()
    }
}

#[cfg(test)]
mod test {
    use expectest::prelude::*;

    use super::*;

    #[derive(Clone)]
    struct TestExample;

    impl ExampleTrait for TestExample {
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
