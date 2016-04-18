use example::linear::Trait as LinearExampleTrait;
use example::linear::weights::Trait as LinearExampleWeightsTrait;
use problem::binary::Trait as BinaryProblemTrait;
use model::binary::linear::Trait as BinaryLinearModelTrait;
use label::binary::Label as BinaryLabel;
use model::binary::linear::owned::Model;
use gradient::linear::Gradient;

use std::cmp;
use rand;

pub trait Trait<P>
    where P: BinaryProblemTrait,
          P::Example: LinearExampleTrait {
    fn eval(&mut self, problem: &P, model: &Model<P::Example>) -> (f64, Gradient<P::Example>);
}

pub struct Step {
    c: f64,
    batch_size: usize,
    rng: rand::XorShiftRng,
}

impl Step {
    pub fn stochastic(c: f64) -> Self {
        Step::mini_batch(c, 1)
    }

    pub fn batch(c: f64) -> Self {
        Step::mini_batch(c, usize::max_value())
    }

    pub fn mini_batch(c: f64, batch_size: usize) -> Self {
        Step {
            c: c,
            batch_size: batch_size,
            rng: rand::weak_rng(),
        }
    }

    fn update_avg_error(previous_avg: f64, current: f64, count: usize) -> f64 {
        (previous_avg * ((count - 1) as f64) / (count as f64)) + (current / (count as f64))
    }
}

impl<P> Trait<P> for Step
    where P: BinaryProblemTrait,
          P::Example: LinearExampleTrait
{
    // type Weights = <P::Example as LinearExampleTrait>::Weights;

    fn eval(&mut self, problem: &P, model: &Model<P::Example>) -> (f64, Gradient<P::Example>) {
        let sample_count = cmp::max(self.batch_size / 2, 1);
        let (error, gradient): (f64, Gradient<P::Example>) = {
            let positive_ids = problem.identifiers(&BinaryLabel::Positive);
            let positive_batch = rand::sample(&mut self.rng, positive_ids, sample_count);
            let positives = positive_batch.into_iter().map(|identifier| {
                (1.0, problem.example(&identifier))
            });
            let negative_ids = problem.identifiers(&BinaryLabel::Negative);
            let negative_batch = rand::sample(&mut self.rng, negative_ids, sample_count);
            let negatives = negative_batch.into_iter().map(|identifier| {
                (-1.0, problem.example(&identifier))
            });
            let results = positives.chain(negatives).filter_map(|(expected, example)| {
                let margin = model.bias() + model.weights().margin(example);
                if (expected * margin) <= self.c {
                    let delta = expected - margin;
                    Some((expected, delta, example))
                } else {
                    None
                }
            });
            results.enumerate().fold((0.0, Gradient::new()), |acc, (i, result)| {
                let (error, gradient) = acc;
                let (expected, delta, example) = result;
                let new_error = Step::update_avg_error(error, delta.abs(), i + 1);
                let new_bias = gradient.bias + expected;
                let new_weights = gradient.weights.apply_example(example, expected);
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

    use example::linear::weights::Trait as WeightsTrait;
    use model::binary::linear::Trait as ModelTrait;

    use example::vector::dense::Example;
    use problem::binary::owned::Problem;
    use gradient::linear::Gradient;
    use model::binary::linear::owned::Model;

    type TestExample = Example<f64>;
    type TestWeights = Example<f64>;

    #[test]
    fn solve() {
        let positives = vec![dense_vec![0.0, 0.1, 0.2]];
        let negatives = vec![dense_vec![-0.0, -0.1, -0.2]];
        let problem = Problem::new(positives, negatives);
        let model = Model::new();
        let mut step = Step::stochastic(1.0);
        let (error, gradient) = step.eval(&problem, &model);
        expect!(gradient).to(be_equal_to(Gradient {
            bias: 0.0, weights: dense_vec![0.0, 0.2, 0.4],
        }));
        expect!(error).to(be_close_to(1.0).delta(0.1));
    }
}
