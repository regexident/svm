use example::Trait as ExampleTrait;

pub trait Trait<E>: Clone
    where E: ExampleTrait
{
    fn new() -> Self;
    fn apply_example(self, example: &E, factor: f64) -> Self;
    fn apply_gradient(self, gradient: &Self) -> Self;
    fn margin(&self, rhs: &E) -> f64;
    fn squared_magnitude(&self) -> f64;
}
