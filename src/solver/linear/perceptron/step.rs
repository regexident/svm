use example::linear::Trait as LinearExampleTrait;
use example::linear::weights::Trait as LinearExampleWeightsTrait;
use problem::binary::Trait as BinaryProblemTrait;
use model::binary::linear::Trait as BinaryLinearModelTrait;

use label::binary::Label as BinaryLabel;

use std::cmp;
use rand;

pub struct Input<P>
    where P: BinaryProblemTrait,
          P::Example: LinearExampleTrait
{
    pub eta: f64,
    pub momentum: f64,
    pub epoch: usize,
    pub problem: P,
    pub bias: f64,
    pub weights: <P::Example as LinearExampleTrait>::Weights,
    pub gradient: (f64, <P::Example as LinearExampleTrait>::Weights),
}

pub struct Output<P>
    where P: BinaryProblemTrait,
          P::Example: LinearExampleTrait
{
    pub error: f64,
    pub epoch: usize,
    pub problem: P,
    pub bias: f64,
    pub weights: <P::Example as LinearExampleTrait>::Weights,
    pub gradient: (f64, <P::Example as LinearExampleTrait>::Weights),
}

pub trait Trait<P>
    where P: BinaryProblemTrait,
          P::Example: LinearExampleTrait {
    fn eval(&mut self, input: Input<P>) -> Output<P>;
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
}

impl<P> Trait<P> for Step
    where P: BinaryProblemTrait,
          P::Example: LinearExampleTrait
{
    fn eval(&mut self, input: Input<P>) -> Output<P> {
        let sample_count = cmp::max(self.batch_size / 2, 1);
        let problem = input.problem;
        let eta = input.eta;
        let bias = input.bias;
        let weights = input.weights;
        let (count, total_error, gradient) = {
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
                let margin = bias + weights.margin(example);
                if (expected * margin) <= self.c {
                    let delta = expected - margin;
                    Some((expected, delta, example))
                } else {
                    None
                }
            });
            results.fold((0, 0.0, (0.0, <P::Example as LinearExampleTrait>::Weights::new())), |acc, result| {
                let (count, total_error, (bias, weights)) = acc;
                let (expected, delta, example) = result;
                let bias_delta = bias + eta * expected;
                let weights_delta = weights.apply_example(example, eta * expected);
                (count + 1, total_error + delta.abs(), (bias_delta, weights_delta))
            })
        };
        let new_bias = (bias + gradient.0) + (input.gradient.0 * input.momentum);
        let new_weights = weights.apply_gradient(&input.gradient.1, input.momentum)
                                 .apply_gradient(&gradient.1, 1.0);
        let error = if count > 0 {
            total_error / f64::from(count)
        } else {
            0.0
        };
        let epoch = input.epoch;
        Output {
            error: error,
            epoch: epoch,
            problem: problem,
            bias: new_bias,
            weights: new_weights,
            gradient: gradient
        }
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

    type TestExample = Example<f64>;
    type TestWeights = Example<f64>;

    #[test]
    fn solve() {
        let positives = vec![dense_vec![0.0, 0.1, 0.2]];
        let negatives = vec![dense_vec![-0.0, -0.1, -0.2]];
        let problem = Problem::new(positives, negatives);
        let input = Input {
            eta: 0.5,
            momentum: 0.0,
            epoch: 0,
            problem: problem,
            bias: 0.0,
            weights: <TestWeights as WeightsTrait<TestExample>>::new(),
            gradient: (0.0, <TestWeights as WeightsTrait<TestExample>>::new())
        };
        let mut step = Step::stochastic(1.0);
        let Output { error, epoch: _, problem: _, bias: _, weights: _, gradient: _ } = step.eval(input);
        expect!(error).to(be_close_to(1.0).delta(0.1));
    }
}
