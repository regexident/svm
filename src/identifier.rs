// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Identifiers used for referencing training examples.
//!
//! Every type that implements `Eq + Ord + Hash + Copy` is a valid `Identifier`.
//!
//! As such *stdlib* comes with batteries already included:
//!
//! - `usize`, `isize`
//! - `u8`, `i8`
//! - `u16`, `i16`
//! - `u32`, `i32`
//! - `i64`, `i64`
//!
//! Implementors of `Identifier` are expected to be light-weight and cheaply copied.

use std::hash::Hash;
use std::ops::Range;

/// A trait for identifying training examples.
pub trait Trait: Eq + Ord + Hash + Copy {}

impl<T> Trait for T where T: Eq + Ord + Hash + Copy {}

pub struct Identifiers(Range<usize>);

impl Identifiers {
    pub fn new(range: Range<usize>) -> Self {
        Identifiers(range)
    }
}

impl Iterator for Identifiers {
    type Item = usize;

    fn next(&mut self) -> Option<Self::Item> {
        (self.0).next()
    }
}
