// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Problems used to produce multi-class models for.

pub mod owned;

use problem::Trait as ProblemTrait;

use label::multi::Trait as MultiLabelTrait;

/// A trait for multi-class problems.
pub trait Trait: ProblemTrait
    where Self: ProblemTrait,
          Self::Label: MultiLabelTrait
{
}
