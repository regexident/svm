// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Heuristics used to speed up/stear non-linear optimization.

// FIXME: Add link to simplified SMO paper
/// A Heuristic based on simplified SMO paper.
pub mod simple;

use example::nonlinear::Trait as ExampleTrait;
use model::binary::nonlinear::optimizable::Trait as NonlinearModelTrait;

use label::binary::Label as BinaryLabel;
use optimizer::nonlinear::Parameters;

/// Sample instance returned by heuristic: `(label, identifier, alpha, margin)`.
pub type Sample<I> = (BinaryLabel, I, f64, f64);

/// A trait for Heuristics.
pub trait Trait {
    /// Returns an optimal sample pair for a given model.
    fn apply<M>(&mut self,
                model: &M,
                parameters: &Parameters)
                -> Option<(Sample<M::Identifier>, Sample<M::Identifier>)>
        where M: NonlinearModelTrait,
              M::Example: ExampleTrait;

    /// Returns `true` iff the Karush–Kuhn–Tucker (KKT) condition is violated, `false` otherwise.
    fn violates_kkt(sign: f64, margin: f64, alpha: f64, tolerance: f64, c: f64) -> bool {
        let e = margin - sign;
        ((e < -tolerance) && (alpha < c)) || ((e > tolerance) && (alpha > 0.0))
    }
}
