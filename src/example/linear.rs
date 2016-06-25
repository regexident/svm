use example::Trait as ExampleTrait;
use weights::Trait as WeightsTrait;

pub trait Trait: ExampleTrait {
    type Weights: WeightsTrait<Self>;
}
