// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Steps used for step-wise non-linear model optimization.

pub mod smo;

use crate::example::nonlinear::NonlinearExample;
use crate::model::binary::nonlinear::optimizable::OptimizableModel;

use crate::gradient::nonlinear::NonlinearGradient;
use crate::heuristic::nonlinear::NonlinearSampleSet;
use crate::parameters::nonlinear::NonlinearParameters;

/// A trait for non-linear optimization steps.
pub trait Step<M>
where
    M: OptimizableModel,
    M::Example: NonlinearExample,
{
    fn eval(
        &mut self,
        model: &M,
        sample_set: NonlinearSampleSet<M::Identifier>,
        parameters: &NonlinearParameters,
    ) -> Option<NonlinearGradient<M::Identifier>>;
}
