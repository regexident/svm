// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Models used to store binary problem solutions.

pub mod linear;
pub mod nonlinear;

use topic::binary::Trait as BinaryTopicTrait;

/// A trait for binary models.
pub trait Trait: BinaryTopicTrait {
    fn margin(&self, example: &Self::Example) -> f64;

    #[cfg_attr(feature = "inline_it", inline)]
    fn sign(&self, label: &Self::Label) -> f64 {
        if self.labels().0 == label {
            1.0
        } else {
            -1.0
        }
    }

    #[cfg_attr(feature = "inline_it", inline)]
    fn predict(&self, example: &Self::Example) -> (&Self::Label, f64) {
        let (lhs_label, rhs_label) = self.labels();
        let margin = self.margin(example);
        if margin > 0.0 {
            (lhs_label, margin.abs())
        } else {
            (rhs_label, margin.abs())
        }
    }
}
