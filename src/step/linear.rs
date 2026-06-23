// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Steps used for step-wise linear model optimization.

pub mod perceptron;

use crate::example::linear::LinearExample;
use crate::model::binary::linear::optimizable::OptimizableLinearModel;

use crate::gradient::linear::LinearGradient;
use crate::heuristic::linear::LinearSampleSet;
use crate::parameters::linear::LinearParameters;

/// A trait for linear optimization steps.
pub trait LinearStep<M>
where
    M: OptimizableLinearModel,
    M::Example: LinearExample,
{
    fn eval(
        &mut self,
        model: &M,
        sample_set: LinearSampleSet<M::Identifier>,
        parameters: &LinearParameters,
    ) -> Option<LinearGradient<M::Example>>;
}
