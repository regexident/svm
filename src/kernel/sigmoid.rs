pub use kernel::Kernel as KernelTrait;
pub use example::Example as ExampleTrait;

#[derive(Clone, PartialEq)]
pub struct Kernel {
    gamma: f64,
    coeff: f64,
}

impl Kernel {
    pub fn new(gamma: f64, coeff: f64) -> Kernel {
        Kernel {
            gamma: gamma,
            coeff: coeff,
        }
    }
}

impl KernelTrait for Kernel {
    fn eval<E: ExampleTrait>(&self, lhs: &E, rhs: &E) -> f64 {
        (self.gamma * lhs.dot(rhs) + self.coeff).tanh()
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
        let kernel = Kernel::new(0.1, 0.2);
        expect!(kernel.eval(&TestExample, &TestExample)).to(be_close_to(0.245));
    }
}
