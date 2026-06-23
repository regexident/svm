// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Heuristics used to speed up/stear non-linear optimization.

/// A Heuristic based on simplified SMO paper.
pub mod simple;

/// Production-quality working set selection heuristic following Platt's algorithm.
pub mod working_set;

use crate::example::nonlinear::NonlinearExample;
use crate::model::binary::nonlinear::optimizable::OptimizableModel;

use crate::parameters::nonlinear::NonlinearParameters;

/// Sample instance returned by heuristic.
#[derive(Clone)]
pub struct NonlinearSample {
    pub sign: f64,
    pub alpha: f64,
    pub margin: f64,
}

impl NonlinearSample {
    /// Returns `true` iff the Karush–Kuhn–Tucker (KKT) condition is violated, `false` otherwise.
    pub fn violates_kkt(&self, parameters: &NonlinearParameters) -> bool {
        let e = self.margin - self.sign;
        ((e < -parameters.tolerance) && (self.alpha < parameters.c))
            || ((e > parameters.tolerance) && (self.alpha > 0.0))
    }
}

/// Sample set of instances returned by heuristic.
#[derive(Clone)]
pub struct NonlinearSampleSet<I> {
    pub identifiers: (I, I),
    pub signs: (f64, f64),
    pub alphas: (f64, f64),
    pub margins: (f64, f64),
}

impl<I> NonlinearSampleSet<I> {
    pub fn new(identifiers: (I, I), samples: (NonlinearSample, NonlinearSample)) -> Self {
        NonlinearSampleSet {
            identifiers: (identifiers.0, identifiers.1),
            signs: (samples.0.sign, samples.1.sign),
            alphas: (samples.0.alpha, samples.1.alpha),
            margins: (samples.0.margin, samples.1.margin),
        }
    }
}

/// A trait for Heuristics.
pub trait Heuristic<M>
where
    M: OptimizableModel,
    M::Example: NonlinearExample,
{
    /// Returns an optimal sample pair for a given model.
    fn apply(
        &mut self,
        model: &M,
        parameters: &NonlinearParameters,
    ) -> Option<NonlinearSampleSet<M::Identifier>>;
}
