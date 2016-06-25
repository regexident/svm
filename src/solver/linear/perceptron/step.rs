use std::cmp;
use itertools::Itertools;

use example::linear::Trait as LinearExampleTrait;
use weights::Trait as LinearExampleWeightsTrait;
use heuristic::dual::Trait as HeuristicTrait;
use model::binary::linear::Trait as BinaryLinearModelTrait;
use problem::binary::Trait as BinaryProblemTrait;

use model::binary::linear::owned::Model;
use gradient::linear::Gradient;

pub trait Trait<P>
    where P: BinaryProblemTrait,
          P::Example: LinearExampleTrait
{
    fn eval(&mut self,
            problem: &P,
            model: &Model<P::Example>)
            -> (f64, Gradient<<P::Example as LinearExampleTrait>::Weights>);
}

pub struct Step<H>
    where H: HeuristicTrait
{
    c: f64,
    batch_size: usize,
    heuristic: H,
}

impl<H> Step<H>
    where H: HeuristicTrait
{
    pub fn stochastic(c: f64, heuristic: H) -> Self {
        Step::mini_batch(c, 1, heuristic)
    }

    pub fn batch(c: f64, heuristic: H) -> Self {
        Step::mini_batch(c, usize::max_value(), heuristic)
    }

    pub fn mini_batch(c: f64, batch_size: usize, heuristic: H) -> Self {
        Step {
            c: c,
            batch_size: batch_size,
            heuristic: heuristic,
        }
    }
}

impl<P, H> Trait<P> for Step<H>
    where P: BinaryProblemTrait,
          P::Example: LinearExampleTrait,
          H: HeuristicTrait
{
    fn eval(&mut self,
            problem: &P,
            model: &Model<P::Example>)
            -> (f64, Gradient<<P::Example as LinearExampleTrait>::Weights>) {
        let sample_count = cmp::max(self.batch_size / 2, 1);
        let (error, gradient): (f64, Gradient<<P::Example as LinearExampleTrait>::Weights>) = {
            let heuristic_result = self.heuristic.next(problem, model, sample_count);
            let ((a_label, a_identifiers), (b_label, b_identifiers)) = heuristic_result;
            let a_float_label: f64 = a_label.into();
            let a = a_identifiers.into_iter()
                .map(|identifier| (a_float_label, problem.example(&identifier)));
            let b_float_label: f64 = b_label.into();
            let b = b_identifiers.into_iter()
                .map(|identifier| (b_float_label, problem.example(&identifier)));
            let results = a.interleave_shortest(b).filter_map(|(expected, example)| {
                let margin = model.bias() + model.weights().margin(example);
                if (expected * margin) <= self.c {
                    let error = margin - expected;
                    Some((error, example))
                } else {
                    None
                }
            });
            results.enumerate().fold((0.0, Gradient::default()), |acc, (i, result)| {
                let (avg_error, gradient) = acc;
                let (error, example) = result;
                let adjusted_avg_error = avg_error * ((i) as f64) / ((i + 1) as f64);
                let adjusted_error = error / ((i + 1) as f64);
                let new_error = adjusted_avg_error + adjusted_error;
                let new_bias = gradient.bias + error;
                let new_weights = gradient.weights.apply_example(example, error);
                let new_gradient = Gradient::new_with(new_bias, new_weights);
                (new_error, new_gradient)
            })
        };
        (error, gradient)
    }
}

#[cfg(test)]
mod test {
    use expectest::prelude::*;

    use super::*;

    use std::iter::FromIterator;

    use model::binary::linear::Trait as BinaryLinearModelTrait;

    use vector::dense::Example;
    use problem::binary::owned::Problem;
    use gradient::linear::Gradient;
    use model::binary::linear::owned::Model;
    use heuristic::random::Heuristic;

    type TestExample = Example<f64>;
    type TestWeights = Example<f64>;

    #[test]
    fn solve() {
        let positives = vec![dense_vec![0.0, 0.1, 0.2]];
        let negatives = vec![dense_vec![-0.0, -0.1, -0.2]];
        let problem = Problem::new(positives, negatives);
        let model = Model::new();
        let heuristic = Heuristic::default();
        let mut step = Step::stochastic(1.0, heuristic);
        let (error, gradient) = step.eval(&problem, &model);
        expect!(gradient).to(be_equal_to(Gradient {
            bias: 0.0,
            weights: dense_vec![0.0, -0.2, -0.4],
        }));
        expect!(error).to(be_close_to(0.0).delta(0.1));
    }
}
