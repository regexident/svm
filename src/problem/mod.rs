pub mod binary;

use identifier::Trait as IdentifierTrait;
use example::Trait as ExampleTrait;
use label::Trait as LabelTrait;

pub trait Trait {
    type Label: LabelTrait;
    type Example: ExampleTrait;
    type Identifier: IdentifierTrait;
    type Identifiers: Iterator<Item = Self::Identifier> + IntoIterator<Item = Self::Identifier> + ExactSizeIterator;

    fn identifiers(&self, label: &Self::Label) -> Self::Identifiers;
    fn example(&self, identifier: &Self::Identifier) -> Option<&Self::Example>;
}
