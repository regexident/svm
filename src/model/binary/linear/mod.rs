pub mod owned;

pub use example::linear::Trait as LinearExampleTrait;
pub use example::linear::weights::Trait as LinearExampleWeightsTrait;
pub use model::binary::Trait as BinaryModelTrait;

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
