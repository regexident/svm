pub mod gaussian;
pub mod linear;
pub mod polynomial;
pub mod sigmoid;

use example::Trait as ExampleTrait;

pub trait Trait<E>: Clone
    where E: ExampleTrait
{
    fn eval(&self, lhs: &E, rhs: &E) -> f64;
}
