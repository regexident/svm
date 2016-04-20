pub mod vector;

pub use example::Trait as ExampleTrait;

pub trait Trait<E>: Clone
    where E: ExampleTrait
{
    fn eval(&self, lhs: &E, rhs: &E) -> f64;
}
