// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Lagrange multipliers used by nonlinear models.

use std::ops::MulAssign;

/// Pair of lagrange multipliers.
#[derive(PartialEq, Debug)]
pub struct Multiplier<I> {
    identifier: I,
    alpha: f64,
}

impl<I> Multiplier<I> {
    pub fn new(identifier: I, alpha: f64) -> Option<Self> {
        if alpha >= 0.0 {
            Some(Multiplier { identifier, alpha })
        } else {
            None
        }
    }

    pub(crate) fn new_unchecked(identifier: I, alpha: f64) -> Self {
        Multiplier { identifier, alpha }
    }

    pub fn identifier(&self) -> &I {
        &self.identifier
    }

    pub fn alpha(&self) -> f64 {
        self.alpha
    }
}

impl<I> MulAssign<f64> for Multiplier<I> {
    fn mul_assign(&mut self, rhs: f64) {
        self.alpha *= rhs;
    }
}
