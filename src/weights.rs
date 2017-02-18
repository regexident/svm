//! Weights used by linear models.

use example::Trait as ExampleTrait;

/// A trait for linear model weights.
pub trait Trait<E>: Clone + Default
    where E: ExampleTrait
{
    fn apply_example(&mut self, example: &E, factor: f64);
    fn apply_gradient(&mut self, gradient: &Self);
    fn dot_product(&self, rhs: &E) -> f64;
}
