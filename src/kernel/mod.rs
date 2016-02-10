pub mod polynomial;
pub mod sigmoid;
pub mod gaussian;

pub use example::vector::nonlinear::Trait as ExampleTrait;

pub trait Trait<E>: Clone
where E: ExampleTrait {
    fn eval(&self, lhs: &E, rhs: &E) -> f64;
}
