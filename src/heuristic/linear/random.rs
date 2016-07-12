use rand;

use std::cmp;

use example::linear::Trait as ExampleTrait;
use model::binary::linear::optimizable::Trait as ModelTrait;
use heuristic::linear::Trait;

use label::binary::Label as BinaryLabel;
use heuristic::linear::Choices;

pub struct Heuristic {
    rng: rand::XorShiftRng,
}

impl Default for Heuristic {
    fn default() -> Self {
        Heuristic { rng: rand::weak_rng() }
    }
}

impl Trait for Heuristic {
    /// The actual number of identifiers returned per binary label is the lesser of `max_count`
    /// and the count of examples in the smaller example set (per label).
    /// This is to reduce bias during training caused by an inbalance of example set sizes.
    fn apply<M>(&mut self, model: &M, max_count: usize) -> Choices<M::Identifier>
        where M: ModelTrait,
              M::Example: ExampleTrait
    {
        let pos_iter = model.identifiers(&BinaryLabel::Positive);
        let neg_iter = model.identifiers(&BinaryLabel::Negative);
        let count = cmp::min(cmp::min(pos_iter.len(), neg_iter.len()), max_count);
        Choices {
            positive: rand::sample(&mut self.rng, pos_iter, count),
            negative: rand::sample(&mut self.rng, neg_iter, count),
        }
    }
}

#[cfg(test)]
mod test {
    use expectest::prelude::*;

    use super::*;

    use std::iter::FromIterator;

    use heuristic::linear::Trait;

    use vector::dense::Vector;
    use problem::binary::owned::Problem as OwnedProblem;
    use model::binary::linear::borrowed::Model;

    type Example = Vector<f64>;
    type Problem = OwnedProblem<Example>;

    #[test]
    fn default() {
        let positive = vec![dense_vec![0.0, 0.1, 0.2]];
        let negative = vec![dense_vec![0.1, 0.2, 0.3]];
        let problem = Problem::new(positive, negative);
        let model = Model::default(&problem);
        let mut subject = Heuristic::default();
        subject.apply(&model, 1);
        // FIXME: Add actual testing code!
    }
}
