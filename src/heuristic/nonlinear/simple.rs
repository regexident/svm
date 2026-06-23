// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

use example::nonlinear::Trait as ExampleTrait;
use heuristic::nonlinear::Trait;
use model::binary::nonlinear::optimizable::Trait as NonlinearModelTrait;
use sampler::Trait as SamplerTrait;

use heuristic::nonlinear::{Parameters, SampleSet};

/// A Heuristic based on simplified SMO paper.
///
/// The heuristic returns a pair of langrange modifiers consisting of:
///
/// - The lhs langrange modifier returned by the problem's sampler
///   which violates the Karush–Kuhn–Tucker (KKT) condition.
/// - A randomly selected langrange modifier.
pub struct Heuristic {
    i: usize,
    j: usize,
}

impl Default for Heuristic {
    #[cfg_attr(feature = "inline_it", inline)]
    fn default() -> Self {
        Heuristic { i: 0, j: 0 }
    }
}

impl<M> Trait<M> for Heuristic
where
    M: NonlinearModelTrait,
    M::Example: ExampleTrait,
{
    #[cfg_attr(feature = "inline_it", inline)]
    fn apply(&mut self, model: &M, parameters: &Parameters) -> Option<SampleSet<M::Identifier>> {
        let (lhs_label, rhs_label) = model.labels();
        let labels = [lhs_label, rhs_label];
        let lhs_label = labels[self.i & 0b1];
        let lhs_sampler = model.sampler(lhs_label);
        let lhs_identifier = lhs_sampler.one();
        let lhs_sample = model.sample(&lhs_identifier);
        if lhs_sample.violates_kkt(parameters) {
            let rhs_label = labels[self.j & 0b1];
            let rhs_sampler = model.sampler(rhs_label);
            let rhs_identifier = rhs_sampler.one();
            let rhs_sample = model.sample(&rhs_identifier);
            self.j += 1;
            Some(SampleSet::new(
                (lhs_identifier, rhs_identifier),
                (lhs_sample, rhs_sample),
            ))
        } else {
            self.i += 1;
            None
        }
    }
}
