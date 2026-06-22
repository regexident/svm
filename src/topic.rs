// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Topics used to define problems and/or models for.

use crate::example::Example;
use crate::label::binary::BinaryLabel;

/// A trait for topics.
pub trait Topic: Sized {
    type Label: BinaryLabel;
    type Example: Example;
}

pub mod binary {
    /// A trait for binary topics.
    pub trait BinaryTopic: super::Topic {
        fn labels(&self) -> (&Self::Label, &Self::Label);
    }
}

pub mod multi {
    pub trait MultiTopic: super::Topic {
        type Labels: IntoIterator<Item = Self::Label>;

        fn labels(&self) -> Self::Labels;
    }
}
