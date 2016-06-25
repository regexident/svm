pub mod binary;

use example::Trait as ExampleTrait;
use label::Trait as LabelTrait;

pub trait Trait {
    type Label: LabelTrait;
    type Example: ExampleTrait;
}
