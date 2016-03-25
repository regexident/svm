pub mod binary;

pub use label::Trait as LabelTrait;
pub use example::Trait as ExampleTrait;

pub trait Trait {
    type Label: LabelTrait;
    type Example: ExampleTrait;
}
