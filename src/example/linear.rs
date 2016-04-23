pub use example::Trait as ExampleTrait;
pub use weights::Trait as WeightsTrait;

pub trait Trait: ExampleTrait {
    type Weights: WeightsTrait<Self>;
}
