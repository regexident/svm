// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! A Heuristic based on random sampling.

use std::cmp;

use crate::example::linear::LinearExample;
use crate::heuristic::linear::LinearHeuristic;
use crate::model::binary::linear::optimizable::OptimizableLinearModel;
use crate::sampler::Sampler;

use crate::heuristic::linear::LinearSampleSet;
use crate::parameters::linear::LinearParameters;

/// A Heuristic based on random sampling.
///
/// The actual number of identifiers returned by `heuristic.apply(…)` per binary label is the
/// lesser of `max_count` and the count of examples in the smaller example set (per label).
/// This is to reduce bias during training caused by an inbalance of example set sizes.
pub struct RandomHeuristic;

impl Default for RandomHeuristic {
    fn default() -> Self {
        RandomHeuristic
    }
}

impl LinearHeuristic for RandomHeuristic {
    fn apply<M>(
        &mut self,
        model: &M,
        parameters: &LinearParameters,
    ) -> LinearSampleSet<M::Identifier>
    where
        M: OptimizableLinearModel,
        M::Example: LinearExample,
    {
        let sub_batch_size = parameters.batch_size / 2;
        let (lhs_label, rhs_label) = model.labels();
        let lhs_sampler = model
            .sampler(lhs_label)
            .expect("labels are from model.labels()");
        let lhs_identifiers = lhs_sampler.multi(sub_batch_size);
        let rhs_sampler = model
            .sampler(rhs_label)
            .expect("labels are from model.labels()");
        let rhs_identifiers = rhs_sampler.multi(sub_batch_size);
        let count = cmp::min(lhs_identifiers.len(), rhs_identifiers.len());
        let lhs = lhs_identifiers.into_iter().take(count).map(|identifier| {
            let sample = model.sample(&identifier);
            (identifier, sample)
        });
        let rhs = rhs_identifiers.into_iter().take(count).map(|identifier| {
            let sample = model.sample(&identifier);
            (identifier, sample)
        });
        let mut samples = vec![];
        for (lhs, rhs) in lhs.zip(rhs) {
            samples.push(lhs);
            samples.push(rhs);
        }
        LinearSampleSet { samples }
    }
}

#[cfg(test)]
mod test {
    // use expectest::prelude::*;

    use super::*;

    use crate::heuristic::linear::LinearHeuristic;

    use crate::label::binary::Label;
    use crate::model::binary::linear::borrowed::BorrowedLinearBinaryModel;
    use crate::parameters::linear::LinearParameters;
    use crate::problem::binary::owned::OwnedBinaryProblem as OwnedProblem;
    use vectors::dense::DenseVec;

    type Example = DenseVec<f64>;
    type Problem = OwnedProblem<Label, Example>;

    #[test]
    fn default() {
        let positive = vec![dense_vec![0.0, 0.1, 0.2]];
        let negative = vec![dense_vec![0.1, 0.2, 0.3]];
        let problem = Problem::new((Label::Positive, positive), (Label::Negative, negative));
        let model = BorrowedLinearBinaryModel::default(&problem);
        let mut subject = RandomHeuristic;
        let parameters = LinearParameters::new(2, 1.0, 0.0001).unwrap();
        let result = subject.apply(&model, &parameters);
        assert_eq!(result.samples.len(), 2);
    }
}
