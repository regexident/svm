pub mod binary;

pub use label::Trait as LabelTrait;
pub use example::Trait as ExampleTrait;

use std::hash::Hash;

pub trait Trait {
    type Label: LabelTrait;
    type Example: ExampleTrait;
    type Identifier: Eq + Hash + Clone;
    type Identifiers: IntoIterator<Item = Self::Identifier> + ExactSizeIterator;

    fn identifiers(&self, label: &Self::Label) -> Self::Identifiers;
    fn example(&self, identifier: &Self::Identifier) -> &Self::Example;
}
