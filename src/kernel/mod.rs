pub mod polynomial;
pub mod sigmoid;
pub mod gaussian;

pub use example::nonlinear::Example as NonLinearExampleTrait;

pub trait Kernel<E>: Clone
where E: NonLinearExampleTrait {
    fn eval(&self, lhs: &E, rhs: &E) -> f64;
}
