use example::linear::Trait as ExampleTrait;
use heuristic::linear::Trait as HeuristicTrait;
use model::binary::linear::optimizable::Trait as OptimizableLinearModelTrait;
use step::linear::Trait;
use weights::Trait as WeightsTrait;

use error::linear::Error;
use gradient::linear::Gradient;
use heuristic::linear::Choices;

pub struct Step {
    c: f64,
    tolerance: f64,
}

impl Step {
    // #[inline]
    // pub fn stochastic(c: f64, tolerance: f64, heuristic: H) -> Self {
    //     Step::mini_batch(c, tolerance, 1, heuristic)
    // }
    //
    // #[inline]
    // pub fn batch(c: f64, tolerance: f64, heuristic: H) -> Self {
    //     Step::mini_batch(c, tolerance, usize::max_value(), heuristic)
    // }
    //
    // #[inline]
    // pub fn mini_batch(c: f64, tolerance: f64, batch_size: usize, heuristic: H) -> Self {
    //     Step {
    //         c: c,
    //         tolerance: tolerance,
    //         batch_size: batch_size,
    //         heuristic: heuristic,
    //     }
    // }

    #[inline]
    pub fn new(c: f64, tolerance: f64) -> Self {
        Step {
            c: c,
            tolerance: tolerance,
        }
    }
}

impl<M> Trait<M> for Step
    where M: OptimizableLinearModelTrait,
          M::Example: ExampleTrait
{
    fn eval(&mut self,
            model: &M,
            choices: Choices<M::Identifier>)
            -> Result<(f64, Gradient<M::Example>), Error> {
        let Choices { positive, negative } = choices;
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
        // FIXME: calculate these in parallel:
        let results = pos.chain(neg).filter_map(|(expected, example)| {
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
    }
}

#[cfg(test)]
mod test {
    use expectest::prelude::*;

    use super::*;

    use std::iter::FromIterator;

    use step::linear::Trait;

    use gradient::linear::Gradient;
    use heuristic::linear::Choices;
    use model::binary::linear::borrowed::Model as BorrowedModel;
    use problem::binary::owned::Problem;
    use vector::dense::Vector;

    type TestExample = Vector<f64>;
    type TestWeights = Vector<f64>;

    #[test]
    fn optimize() {
        let positives = vec![dense_vec![0.0, 0.1, 0.2]];
        let negatives = vec![dense_vec![-0.0, -0.1, -0.2]];
        let problem = Problem::new(positives, negatives);
        let model = BorrowedModel::default(&problem);
        let mut step = Step::new(1.0, 0.0001);
        let choices = Choices {
            positive: vec![0],
            negative: vec![1],
        };
        let (error, gradient) = step.eval(&model, choices).unwrap();
        expect!(gradient).to(be_equal_to(Gradient {
            bias: 0.0,
            weights: dense_vec![0.0, 0.2, 0.4],
        }));
        expect!(error).to(be_close_to(0.0).delta(0.1));
    }
}
