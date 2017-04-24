// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Topics used to define problems and/or models for.

pub mod range;

use identifier::Trait as IdentifierTrait;

/// A trait for problem sampling.
pub trait Trait: Sized {
    type Identifier: IdentifierTrait;

    fn len(&self) -> usize;

    fn one(&self) -> Self::Identifier;
    fn multi(&self, count: usize) -> Vec<Self::Identifier>;
}
