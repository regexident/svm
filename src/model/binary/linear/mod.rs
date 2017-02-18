// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Models used to store linear binary problem solutions.

pub mod owned;
pub mod borrowed;

use example::linear::Trait as ExampleTrait;
use model::binary::Trait as ModelTrait;

/// A trait for linear binary models.
pub trait Trait: ModelTrait
    where Self::Example: ExampleTrait
{
    fn bias(&self) -> f64;
    fn weights(&self) -> &<<Self as ModelTrait>::Example as ExampleTrait>::Weights;
}

pub mod optimizable {
    //! Models used to optimize linear binary problem solutions.

    use example::linear::Trait as ExampleTrait;
    use identifier::Trait as IdentifierTrait;
    use model::binary::linear::Trait as LinearModelTrait;
    use model::binary::Trait as ModelTrait;

    use gradient::linear::Gradient;
    use label::binary::Label as BinaryLabel;

    /// A trait for optimizable linear binary models.
    pub trait Trait: LinearModelTrait
        where Self::Example: ExampleTrait
    {
        type Identifier: IdentifierTrait;
        type Identifiers: IntoIterator<Item = Self::Identifier> + Clone + ExactSizeIterator;

        fn update(&mut self, gradient: Gradient<Self::Example>);

        fn identifiers(&self) -> Self::Identifiers;
        fn identifiers_for(&self, label: &BinaryLabel) -> Self::Identifiers;
        fn label(&self, identifier: &Self::Identifier) -> BinaryLabel;
        fn example(&self, identifier: &Self::Identifier) -> &<Self as ModelTrait>::Example;
    }
}
