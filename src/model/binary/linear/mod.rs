pub mod owned;

use example::linear::Trait as ExampleTrait;

pub trait Trait: Default {
    type Example: ExampleTrait;

    fn new_with(bias: f64, weights: <Self::Example as ExampleTrait>::Weights) -> Self;

    fn update(self, bias: f64, weights: <Self::Example as ExampleTrait>::Weights) -> Self;

    fn bias(&self) -> f64;
    fn weights(&self) -> &<Self::Example as ExampleTrait>::Weights;
}
