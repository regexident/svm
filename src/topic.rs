// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Topics used to define problems and/or models for.

use crate::example::Trait as ExampleTrait;
use crate::label::binary::Trait as LabelTrait;

/// A trait for topics.
pub trait Trait: Sized {
    type Label: LabelTrait;
    type Example: ExampleTrait;
}

pub mod binary {
    /// A trait for binary topics.
    pub trait Trait: super::Trait {
        fn labels(&self) -> (&Self::Label, &Self::Label);
    }
}

pub mod multi {
    pub trait Trait: super::Trait {
        type Labels: IntoIterator<Item = Self::Label>;

        fn labels(&self) -> Self::Labels;
    }
}
