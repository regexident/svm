// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

use crate::example::nonlinear::NonlinearExample;
use crate::model::binary::nonlinear::optimizable::OptimizableModel;
use crate::sampler::Sampler;

use crate::heuristic::nonlinear::NonlinearSampleSet;
use crate::parameters::nonlinear::NonlinearParameters;

/// A Heuristic based on simplified SMO paper.
///
/// The heuristic returns a pair of langrange modifiers consisting of:
///
/// - The lhs langrange modifier returned by the problem's sampler
///   which violates the Karush–Kuhn–Tucker (KKT) condition.
/// - A randomly selected langrange modifier.
#[derive(Default)]
pub struct SimpleHeuristic {
    i: usize,
    j: usize,
}

impl<M> super::Heuristic<M> for SimpleHeuristic
where
    M: OptimizableModel,
    M::Example: NonlinearExample,
{
    fn apply(
        &mut self,
        model: &M,
        parameters: &NonlinearParameters,
    ) -> Option<NonlinearSampleSet<M::Identifier>> {
        let (lhs_label, rhs_label) = model.labels();
        let labels = [lhs_label, rhs_label];
        let lhs_toggle = (self.i & 1) == 1;
        let lhs_label = labels[lhs_toggle as usize];
        let lhs_sampler = model
            .sampler(lhs_label)
            .expect("labels are from model.labels()");
        let lhs_identifier = lhs_sampler.one();
        let lhs_sample = model.sample(&lhs_identifier);
        if lhs_sample.violates_kkt(parameters) {
            let rhs_label = labels[(!lhs_toggle) as usize];
            let rhs_sampler = model
                .sampler(rhs_label)
                .expect("labels are from model.labels()");
            let rhs_identifier = rhs_sampler.one();
            let rhs_sample = model.sample(&rhs_identifier);
            self.j += 1;
            Some(NonlinearSampleSet::new(
                (lhs_identifier, rhs_identifier),
                (lhs_sample, rhs_sample),
            ))
        } else {
            self.i += 1;
            None
        }
    }
}
