// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! A Heuristic based on random sampling.

use rand;

use std::cmp;

use example::linear::Trait as ExampleTrait;
use heuristic::linear::Trait;
use model::binary::linear::optimizable::Trait as ModelTrait;

use heuristic::linear::{Parameters, Sample, SampleSet};

/// A Heuristic based on random sampling.
///
/// The actual number of identifiers returned by `heuristic.apply(…)` per binary label is the
/// lesser of `max_count` and the count of examples in the smaller example set (per label).
/// This is to reduce bias during training caused by an inbalance of example set sizes.
pub struct Heuristic {
    rng: rand::XorShiftRng,
}

impl Default for Heuristic {
    #[cfg_attr(feature="inline_it", inline)]
    fn default() -> Self {
        Heuristic { rng: rand::weak_rng() }
    }
}

impl Trait for Heuristic {
    #[cfg_attr(feature="flame_it", flame)]
    #[cfg_attr(feature="inline_it", inline)]
    fn apply<M>(&mut self, model: &M, parameters: &Parameters) -> SampleSet<M::Identifier>
        where M: ModelTrait,
              M::Example: ExampleTrait
    {
        let sub_batch_size = parameters.batch_size / 2;
        let (lhs_label, rhs_label) = model.labels();
        let lhs_iter = model.identifiers(lhs_label);
        let rhs_iter = model.identifiers(rhs_label);
        let lhs = rand::sample(&mut self.rng, lhs_iter, sub_batch_size)
            .into_iter()
            .map(|identifier| {
                     Sample {
                         identifier: identifier,
                         sign: model.sign(lhs_label),
                     }
                 });
        let rhs = rand::sample(&mut self.rng, rhs_iter, sub_batch_size)
            .into_iter()
            .map(|identifier| {
                     Sample {
                         identifier: identifier,
                         sign: model.sign(rhs_label),
                     }
                 });
        let count = cmp::min(lhs.len(), rhs.len());
        let mut samples = vec![];
        for (lhs, rhs) in lhs.into_iter().take(count).zip(rhs.into_iter().take(count)) {
            samples.push(lhs);
            samples.push(rhs);
        }
        SampleSet { samples: samples }
    }
}

#[cfg(test)]
mod test {
    // use expectest::prelude::*;

    use super::*;

    use std::iter::FromIterator;

    use heuristic::linear::Trait;

    use label::binary::Label;
    use model::binary::linear::borrowed::Model;
    use parameters::linear::Parameters;
    use problem::binary::owned::Problem as OwnedProblem;
    use vectors::DenseVector;

    type Example = DenseVector<f64>;
    type Problem = OwnedProblem<Label, Example>;

    #[test]
    fn default() {
        let positive = vec![dense_vec![0.0, 0.1, 0.2]];
        let negative = vec![dense_vec![0.1, 0.2, 0.3]];
        let problem = Problem::new((Label::Positive, positive), (Label::Negative, negative));
        let model = Model::default(&problem);
        let mut subject = Heuristic::default();
        let parameters = Parameters {
            batch_size: 2,
            c: 1.0,
            tolerance: 0.0001,
        };
        let _result = subject.apply(&model, &parameters);
        // FIXME: Add actual testing code!
    }
}
