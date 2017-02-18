// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Models used to store binary problem solutions.

pub mod linear;
pub mod nonlinear;

use label::binary::Label as BinaryLabel;

/// A trait for binary models.
pub trait Trait: Sized {
    type Example;

    fn margin(&self, example: &Self::Example) -> f64;

    #[inline]
    fn predict(&self, example: &Self::Example) -> (BinaryLabel, f64) {
        let margin = self.margin(example);
        if margin > 0.0 {
            (BinaryLabel::Positive, margin.abs())
        } else {
            (BinaryLabel::Negative, margin.abs())
        }
    }
}
