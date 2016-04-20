pub mod owned;

use example::linear::Trait as LinearExampleTrait;
use model::binary::Trait as BinaryModelTrait;
use example::linear::weights::Trait as LinearExampleWeightsTrait;

pub trait Trait: BinaryModelTrait
    where Self::Example: LinearExampleTrait
{
    type LinearExample: LinearExampleTrait;
    type Weights: LinearExampleWeightsTrait<Self::Example>;
    fn new() -> Self;
    fn new_with(bias: f64, weights: Self::Weights) -> Self;

    fn update(self, bias: f64, weights: Self::Weights) -> Self;

    fn bias(&self) -> f64;
    fn weights(&self) -> &Self::Weights;
}
