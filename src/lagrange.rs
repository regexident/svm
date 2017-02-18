// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Lagrange multipliers used by nonlinear models.

use std::fmt;

/// Pair of lagrange multipliers.
#[derive(PartialEq)]
pub struct Pair<I> {
    pub first: (I, f64),
    pub second: (I, f64),
}

impl<I> Pair<I> {
    pub fn new(first: (I, f64), second: (I, f64)) -> Self {
        Pair {
            first: first,
            second: second,
        }
    }
}

impl<I> fmt::Debug for Pair<I>
    where I: fmt::Debug
{
    fn fmt(&self, f: &mut ::std::fmt::Formatter) -> ::std::fmt::Result {
        let _ = write!(f, "{{ ");
        let _ = write!(f, "({:?}, {:?}), ", self.first.0, self.first.1);
        let _ = write!(f, "({:?}, {:?})", self.second.0, self.second.1);
        let _ = write!(f, " }}");
        Ok(())
    }
}
