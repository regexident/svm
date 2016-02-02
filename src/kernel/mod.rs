pub mod linear;
pub mod polynomial;
pub mod sigmoid;
pub mod gaussian;

use example::Example as ExampleTrait;

pub trait Kernel: Clone {
    fn eval<E>(&self, lhs: &E, rhs: &E) -> f64
    where E: ExampleTrait;
}

pub trait LinearKernel: Kernel {

}

pub trait NonLinearKernel: Kernel {

}
