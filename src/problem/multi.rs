// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Problems used to produce multi-class models for.

pub mod owned;

use crate::label::multi::Trait as MultiLabelTrait;
use crate::problem::Trait as ProblemTrait;

/// A trait for multi-class problems.
// pub trait Trait: ProblemTrait where Self::Label: MultiLabelTrait {}

pub trait Trait: ProblemTrait
where
    Self::Label: MultiLabelTrait,
{
}
