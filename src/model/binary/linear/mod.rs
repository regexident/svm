pub mod owned;

use example::linear::Trait as ExampleTrait;
use weights::Trait as WeightsTrait;

pub trait Trait {
    type Example: ExampleTrait;
    type Weights: WeightsTrait<Self::Example>;
    fn new() -> Self;
    fn new_with(bias: f64, weights: Self::Weights) -> Self;

    fn update(self, bias: f64, weights: Self::Weights) -> Self;

    fn bias(&self) -> f64;
    fn weights(&self) -> &Self::Weights;
}
