use rand;

use std::cmp;
use std::iter::Cycle;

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
    fn next<M>(&mut self, model: &M, count: usize) -> Option<Choices<M::Identifier>>
        where M: ModelTrait,
              M::Example: ExampleTrait
    {
        let (pos_iter, neg_iter) = (model.identifiers(&BinaryLabel::Positive),
                                    model.identifiers(&BinaryLabel::Negative));
        let (pos_len, neg_len) = (pos_iter.len(), neg_iter.len());
        let max_length = cmp::max(pos_len, neg_len);
        let min_length = cmp::min(pos_len, neg_len);
        let (positive, negative): (Vec<_>, Vec<_>) = (rand::sample(&mut self.rng, pos_iter, count),
                                                      rand::sample(&mut self.rng, neg_iter, count));
        // let (positive, negative): (Vec<_>, Vec<_>) = if min_length >= count {
        //     (
        //         rand::sample(&mut self.rng, pos_iter, count),
        //         rand::sample(&mut self.rng, neg_iter, count),
        //     )
        // } else {
        //     // ensure uniform sampling by cycling iterators:
        //     let take_len = (count / min_length) * min_length;
        //     (
        //         rand::sample(&mut self.rng, pos_iter.cycle().take(take_len), count),
        //         rand::sample(&mut self.rng, neg_iter.cycle().take(take_len), count),
        //     )
        // };
        Some(Choices {
            positive: positive,
            negative: negative,
        })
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
        let problem = Problem::new(vec![
            dense_vec![0.0, 0.1, 0.2],
        ],
                                   vec![
            dense_vec![0.1, 0.2, 0.3],
        ]);
        let model = Model::default(&problem);
        let mut subject = Heuristic::default();
        subject.next(&model, 1);
    }
}
