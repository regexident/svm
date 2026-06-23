// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Heuristics used to speed up/stear linear optimization.

pub mod random;

use crate::example::linear::LinearExample;
use crate::model::binary::linear::optimizable::OptimizableLinearModel;

use crate::parameters::linear::LinearParameters;

/// Sample instance returned by heuristic.
#[derive(Clone)]
pub struct LinearSample {
    pub sign: f64,
    pub margin: f64,
}

/// Sample set of instances returned by heuristic.
#[derive(Clone)]
pub struct LinearSampleSet<I> {
    pub samples: Vec<(I, LinearSample)>,
}

/// A trait for Heuristics.
pub trait LinearHeuristic {
    /// Returns an optimal sample set for a given model.
    fn apply<M>(
        &mut self,
        model: &M,
        parameters: &LinearParameters,
    ) -> LinearSampleSet<M::Identifier>
    where
        M: OptimizableLinearModel,
        M::Example: LinearExample;
}
