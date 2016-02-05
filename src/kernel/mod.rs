pub mod polynomial;
pub mod sigmoid;
pub mod gaussian;

pub use example::nonlinear::Trait as NonLinearExampleTrait;

pub trait Trait<E>: Clone
where E: NonLinearExampleTrait {
    fn eval(&self, lhs: &E, rhs: &E) -> f64;
}
