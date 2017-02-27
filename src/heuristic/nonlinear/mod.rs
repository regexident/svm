// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Heuristics used to speed up/stear non-linear optimization.

// FIXME: Add link to simplified SMO paper
/// A Heuristic based on simplified SMO paper.
pub mod simple;

use example::nonlinear::Trait as ExampleTrait;
use model::binary::nonlinear::optimizable::Trait as NonlinearModelTrait;

use parameters::nonlinear::Parameters;

/// Sample instance returned by heuristic.
#[derive(Clone)]
pub struct Sample<I> {
    pub identifier: I,
    pub sign: f64,
    pub alpha: f64,
    pub margin: f64,
}

/// Sample set of instances returned by heuristic.
#[derive(Clone)]
pub struct SampleSet<I> {
    pub lhs: Sample<I>,
    pub rhs: Sample<I>,
}

/// A trait for Heuristics.
pub trait Trait {
    /// Returns an optimal sample pair for a given model.
    fn apply<M>(&mut self, model: &M, parameters: &Parameters) -> Option<SampleSet<M::Identifier>>
        where M: NonlinearModelTrait,
              M::Example: ExampleTrait;

    /// Returns `true` iff the Karush–Kuhn–Tucker (KKT) condition is violated, `false` otherwise.
    fn violates_kkt(sign: f64, margin: f64, alpha: f64, parameters: &Parameters) -> bool {
        let e = margin - sign;
        ((e < -parameters.tolerance) && (alpha < parameters.c)) ||
        ((e > parameters.tolerance) && (alpha > 0.0))
    }
}
