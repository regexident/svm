pub mod owned;

pub use label::Trait as LabelTrait;
pub use example::Trait as ExampleTrait;

use std::hash::Hash;

pub trait Trait {
    type Identifier: Eq + Hash + Clone;
    type Example: ExampleTrait;
    type Identifiers: IntoIterator<Item=Self::Identifier> where Iterator: ExactSizeIterator;

    fn identifiers(&self) -> Self::Identifiers;
    fn get(&self, identifier: &Self::Identifier) -> &Self::Example;
}
