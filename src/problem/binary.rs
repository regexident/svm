// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Problems used to produce binary models for.

pub mod borrowed;
pub mod owned;

use crate::problem::Problem;
use crate::topic::binary::BinaryTopic;

/// A trait for binary problems.
pub trait BinaryProblem: BinaryTopic + Problem {}
