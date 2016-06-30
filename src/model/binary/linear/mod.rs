pub mod owned;

use problem::binary::Trait as ProblemTrait;
use example::linear::Trait as ExampleTrait;
use gradient::linear::Gradient;

pub trait Trait: Sized + Default {
    type Example: ExampleTrait;

    #[inline]
    fn default_with<P>(problem: &P) -> Self where P: ProblemTrait<Example = Self::Example>;
    fn new_with(bias: f64, weights: <Self::Example as ExampleTrait>::Weights) -> Self;

    fn update(self, gradient: Gradient<Self>) -> Self;

    fn bias(&self) -> f64;
    fn weights(&self) -> &<Self::Example as ExampleTrait>::Weights;
}
