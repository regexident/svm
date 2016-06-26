pub mod owned;

use example::linear::Trait as LinearExampleTrait;
use weights::Trait as LinearExampleWeightsTrait;

pub trait Trait {
    type Example: LinearExampleTrait;
    type Weights: LinearExampleWeightsTrait<Self::Example>;
    fn new() -> Self;
    fn new_with(bias: f64, weights: Self::Weights) -> Self;

    fn update(self, bias: f64, weights: Self::Weights) -> Self;

    fn bias(&self) -> f64;
    fn weights(&self) -> &Self::Weights;
}
