// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Problems used to produce models for.

pub mod binary;

use example::Trait as ExampleTrait;
use identifier::Trait as IdentifierTrait;
use label::Trait as LabelTrait;

use label::binary::Label as BinaryLabel;

/// A trait for problems.
pub trait Trait {
    type Label: LabelTrait;
    type Example: ExampleTrait;
    type Identifier: IdentifierTrait;
    type Identifiers: Iterator<Item = Self::Identifier> + IntoIterator<Item = Self::Identifier> + ExactSizeIterator;

    fn identifiers(&self) -> Self::Identifiers;
    fn identifiers_for(&self, label: &Self::Label) -> Self::Identifiers;
    fn label(&self, identifier: &Self::Identifier) -> BinaryLabel;
    fn example(&self, identifier: &Self::Identifier) -> &Self::Example;
}
