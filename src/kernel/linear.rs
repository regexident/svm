pub use kernel::Kernel as KernelTrait;
pub use kernel::LinearKernel as LinearKernelTrait;
pub use example::Example as ExampleTrait;

#[derive(Clone, PartialEq)]
pub struct Kernel;

impl Kernel {
    pub fn new() -> Kernel {
        Kernel
    }
}

impl KernelTrait for Kernel {
    fn eval<E: ExampleTrait>(&self, lhs: &E, rhs: &E) -> f64 {
        lhs.dot(rhs)
    }
}

impl LinearKernelTrait for Kernel {}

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
        let kernel = Kernel::new();
        expect!(kernel.eval(&TestExample, &TestExample)).to(be_equal_to(0.5));
    }
}
