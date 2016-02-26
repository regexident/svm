pub mod binary;

pub use label::Trait as LabelTrait;
pub use example::Trait as ExampleTrait;
pub use example_set::Trait as ExampleSetTrait;

pub trait Trait {
    type Label: LabelTrait;
    type Example: ExampleTrait;
    type ExampleSet: ExampleSetTrait<Example=Self::Example>;
    fn example_set(&self, label: &Self::Label) -> &Self::ExampleSet;
}
