pub mod owned;

use example::vector::linear::Trait as LinearExampleTrait;
use model::binary::Trait as BinaryModelTrait;
use example::vector::linear::weights::Trait as LinearExampleWeightsTrait;

pub trait Trait: BinaryModelTrait
where Self::Example: LinearExampleTrait {
    type LinearExample: LinearExampleTrait;
    type Weights: LinearExampleWeightsTrait<Self::Example>;
    fn new(bias: f64, weights: Self::Weights) -> Self;

    fn bias(&self) -> f64;
    fn weights(&self) -> &Self::Weights;

    fn into_tuple(self) -> (f64, Self::Weights);
}
