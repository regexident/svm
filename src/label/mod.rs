// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Labels used for distinguishing between classes.

pub mod binary;
pub mod multi;
pub mod tree;

use std::hash::Hash;
use std::ops::Not;

/// A trait for training labels.
pub trait Trait: Clone + Eq + Hash + Not {
    /// Returns `true` iff `self` is a member of `rhs`, otherwise `false`.
    fn is_member_of(&self, rhs: &Self) -> bool;
}
