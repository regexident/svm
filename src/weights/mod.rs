use example::Trait as ExampleTrait;

pub trait Trait<E>: Clone + Default
    where E: ExampleTrait
{
    fn apply_example(self, example: &E, factor: f64) -> Self;
    fn apply_gradient(self, gradient: &Self) -> Self;
    fn dot_product(&self, rhs: &E) -> f64;
    fn squared_magnitude(&self) -> f64;
}
