// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Problems used to produce binary models for.

pub mod borrowed;
pub mod owned;

use crate::problem::Trait as ProblemTrait;
use crate::topic::binary::Trait as TopicTrait;

/// A trait for binary problems.
pub trait Trait: TopicTrait + ProblemTrait {}
