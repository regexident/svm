use std::cmp;
use itertools::Itertools;

use example::linear::Trait as ExampleTrait;
use weights::Trait as WeightsTrait;
use heuristic::linear::Trait as HeuristicTrait;
use model::binary::linear::optimizable::Trait as OptimizableLinearModelTrait;
use step::linear::Trait;

use gradient::linear::Gradient;
use heuristic::linear::Choices;
use error::linear::Error;

pub struct Step<H>
    where H: HeuristicTrait
{
    c: f64,
    tolerance: f64,
    batch_size: usize,
    heuristic: H,
}

impl<H> Step<H>
    where H: HeuristicTrait
{
    #[inline]
    pub fn stochastic(c: f64, tolerance: f64, heuristic: H) -> Self {
        Step::mini_batch(c, tolerance, 1, heuristic)
    }

    #[inline]
    pub fn batch(c: f64, tolerance: f64, heuristic: H) -> Self {
        Step::mini_batch(c, tolerance, usize::max_value(), heuristic)
    }

    #[inline]
    pub fn mini_batch(c: f64, tolerance: f64, batch_size: usize, heuristic: H) -> Self {
        Step {
            c: c,
            tolerance: tolerance,
            batch_size: batch_size,
            heuristic: heuristic,
        }
    }
}

impl<M, H> Trait<M> for Step<H>
    where M: OptimizableLinearModelTrait,
          M::Example: ExampleTrait,
          H: HeuristicTrait
{
    fn eval(&mut self, model: &M) -> Result<(f64, Gradient<M::Example>), Error> {
        let sample_count = cmp::max(self.batch_size / 2, 1);
        let result = self.heuristic.apply(model, sample_count);
        result.map_or_else(|| Ok((0.0, Gradient::default())),
                           |Choices { positive, negative }| {
            let pos = positive.into_iter()
                .map(|identifier| {
                    let example = model.example(&identifier).expect("Dangling identifier.");
                    (1.0, example)
                });
            let neg = negative.into_iter()
                .map(|identifier| {
                    let example = model.example(&identifier).expect("Dangling identifier.");
                    (-1.0, example)
                });
            let results = pos.interleave_shortest(neg).filter_map(|(expected, example)| {
                let margin = model.margin(example);
                if (expected * margin) <= self.c {
                    let error = expected - margin;
                    Some((error, example))
                } else {
                    None
                }
            });
            let mut gradient: Gradient<M::Example> = Gradient::default();
            let mut avg_error = 0.0;
            for (i, (error, example)) in results.enumerate() {
                if (error > (0.0 - self.tolerance)) && (error < (0.0 + self.tolerance)) {
                    continue;
                }
                let adjusted_avg_error = avg_error * ((i) as f64) / ((i + 1) as f64);
                let adjusted_error = error / ((i + 1) as f64);
                avg_error = adjusted_avg_error + adjusted_error;
                gradient.bias += error;
                gradient.weights.apply_example(example, error);
            }
            Ok((avg_error, gradient))
        })
    }
}

#[cfg(test)]
mod test {
    use expectest::prelude::*;

    use super::*;

    use std::iter::FromIterator;

    use step::linear::Trait;

    use vector::dense::Vector;
    use problem::binary::owned::Problem;
    use gradient::linear::Gradient;
    use model::binary::linear::borrowed::Model as BorrowedModel;
    use heuristic::linear::random::Heuristic;

    type TestExample = Vector<f64>;
    type TestWeights = Vector<f64>;

    #[test]
    fn optimize() {
        let positives = vec![dense_vec![0.0, 0.1, 0.2]];
        let negatives = vec![dense_vec![-0.0, -0.1, -0.2]];
        let problem = Problem::new(positives, negatives);
        let model = BorrowedModel::default(&problem);
        let heuristic = Heuristic::default();
        let mut step = Step::stochastic(1.0, 0.0001, heuristic);
        let (error, gradient) = step.eval(&model).unwrap();
        expect!(gradient).to(be_equal_to(Gradient {
            bias: 0.0,
            weights: dense_vec![0.0, 0.2, 0.4],
        }));
        expect!(error).to(be_close_to(0.0).delta(0.1));
    }
}
