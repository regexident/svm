// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Lagrange multipliers used by nonlinear models.

/// Pair of lagrange multipliers.
#[derive(PartialEq, Debug)]
pub struct Multiplier<I> {
    pub identifier: I,
    pub alpha: f64,
}
