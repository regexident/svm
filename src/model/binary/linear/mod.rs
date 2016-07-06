pub mod owned;
pub mod borrowed;

use example::linear::Trait as ExampleTrait;
use model::binary::Trait as ModelTrait;

pub trait Trait: ModelTrait
    where Self::Example: ExampleTrait
{
    fn bias(&self) -> f64;
    fn weights(&self) -> &<<Self as ModelTrait>::Example as ExampleTrait>::Weights;
}

pub mod optimizable {
    use std::hash::Hash;

    use identifier::Trait as IdentifierTrait;
    use example::linear::Trait as ExampleTrait;
    use model::binary::Trait as ModelTrait;
    use model::binary::linear::Trait as LinearModelTrait;

    use gradient::linear::Gradient;
    use label::binary::Label as BinaryLabel;

    pub trait Trait: LinearModelTrait
        where Self::Example: ExampleTrait
    {
        type Identifier: IdentifierTrait;
        type Identifiers: IntoIterator<Item = Self::Identifier> + ExactSizeIterator;

        fn update(&mut self, gradient: Gradient<Self::Example>);

        fn identifiers(&self, label: &BinaryLabel) -> Self::Identifiers;
        fn example(&self, identifier: &Self::Identifier) -> &<Self as ModelTrait>::Example;
    }
}
