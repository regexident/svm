// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! A Heuristic based on random sampling.

use rand;

use std::cmp;

use example::linear::Trait as ExampleTrait;
use heuristic::linear::Trait;
use model::binary::linear::optimizable::Trait as ModelTrait;

use heuristic::linear::Sample;
use label::binary::Label;
use optimizer::linear::Parameters;

/// A Heuristic based on random sampling.
///
/// The actual number of identifiers returned by `heuristic.apply(…)` per binary label is the
/// lesser of `max_count` and the count of examples in the smaller example set (per label).
/// This is to reduce bias during training caused by an inbalance of example set sizes.
pub struct Heuristic {
    rng: rand::XorShiftRng,
}

impl Default for Heuristic {
    #[inline]
    fn default() -> Self {
        Heuristic { rng: rand::weak_rng() }
    }
}

impl Trait for Heuristic {
    #[inline]
    fn apply<M>(&mut self, model: &M, parameters: &Parameters) -> Vec<Sample<M::Identifier>>
        where M: ModelTrait,
              M::Example: ExampleTrait
    {
        let sub_batch_size = parameters.batch_size / 2;
        let pos_iter = model.identifiers_for(&Label::Positive);
        let neg_iter = model.identifiers_for(&Label::Negative);
        let count = cmp::min(cmp::min(pos_iter.len(), neg_iter.len()), sub_batch_size);
        let positive = rand::sample(&mut self.rng, pos_iter, count)
            .into_iter()
            .map(|identifier| (Label::Positive, identifier));
        let negative = rand::sample(&mut self.rng, neg_iter, count)
            .into_iter()
            .map(|identifier| (Label::Negative, identifier));
        let mut samples = vec![];
        for (positive, negative) in positive.zip(negative) {
            samples.push(positive);
            samples.push(negative);
        }
        samples
    }
}

#[cfg(test)]
mod test {
    // use expectest::prelude::*;

    use super::*;

    use std::iter::FromIterator;

    use heuristic::linear::Trait;

    use model::binary::linear::borrowed::Model;
    use optimizer::linear::Parameters;
    use problem::binary::owned::Problem as OwnedProblem;
    use vectors::DenseVector;

    type Example = DenseVector<f64>;
    type Problem = OwnedProblem<Example>;

    #[test]
    fn default() {
        let positive = vec![dense_vec![0.0, 0.1, 0.2]];
        let negative = vec![dense_vec![0.1, 0.2, 0.3]];
        let problem = Problem::new(positive, negative);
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
