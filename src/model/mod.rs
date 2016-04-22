pub mod binary;

pub use example::Trait as ExampleTrait;
pub use label::Trait as LabelTrait;

pub trait Trait {
    type Label: LabelTrait;
    type Example: ExampleTrait;
}
