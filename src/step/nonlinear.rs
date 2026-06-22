// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Steps used for step-wise non-linear model optimization.

pub mod smo;

use crate::example::nonlinear::Trait as ExampleTrait;
use crate::model::binary::nonlinear::optimizable::Trait as ModelTrait;

use crate::gradient::nonlinear::Gradient;
use crate::heuristic::nonlinear::SampleSet;
use crate::parameters::nonlinear::Parameters;

/// A trait for non-linear optimization steps.
pub trait Trait<M>
where
    M: ModelTrait,
    M::Example: ExampleTrait,
{
    fn eval(
        &mut self,
        model: &M,
        sample_set: SampleSet<M::Identifier>,
        parameters: &Parameters,
    ) -> Option<Gradient<M::Identifier>>;
}
