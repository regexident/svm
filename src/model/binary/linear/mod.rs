pub mod owned;

use example::vector::linear::Trait as LinearExampleTrait;
use model::binary::Trait as BinaryModelTrait;
use example::vector::linear::weights::Trait as WeightsTrait;

pub trait Trait: BinaryModelTrait
where Self::Example: LinearExampleTrait {
    type Weights: WeightsTrait<Self::Example>;
    fn new(bias: f64, weights: Self::Weights) -> Self;

    fn bias(&self) -> f64;
    fn weights(&self) -> &Self::Weights;
}
