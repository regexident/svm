pub use example::Trait as ExampleTrait;
pub use weights::Trait as LinearExampleWeightsTrait;
pub use vector::Trait as VectorTrait;
pub use vector::{AddAssign, AddAssignScaled};

pub trait Trait<E>: Clone
    where E: ExampleTrait
{
    fn new() -> Self;
    fn apply_example(self, example: &E, factor: f64) -> Self;
    fn apply_gradient(self, gradient: &Self) -> Self;
    fn margin(&self, rhs: &E) -> f64;
    fn squared_magnitude(&self) -> f64;
}
