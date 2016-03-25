use example::linear::Trait as LinearExampleTrait;
use example::linear::weights::Trait as LinearExampleWeightsTrait;
use problem::binary::Trait as BinaryProblemTrait;
use model::binary::linear::Trait as BinaryLinearModelTrait;

use label::binary::Label as BinaryLabel;

use std::cmp;
use rand;

pub struct State<P>
    where P: BinaryProblemTrait,
          P::Example: LinearExampleTrait
{
    pub bias: f64,
    pub weights: <P::Example as LinearExampleTrait>::Weights,
    pub gradient: (f64, <P::Example as LinearExampleTrait>::Weights),
    pub error: f64,
}

pub trait Trait<P>
    where P: BinaryProblemTrait,
          P::Example: LinearExampleTrait {
    fn eval(&mut self, problem: &P, eta: f64, momentum: f64, state: State<P>) -> State<P>;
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
    fn eval(&mut self, problem: &P, eta: f64, momentum: f64, state: State<P>) -> State<P> {
        let sample_count = cmp::max(self.batch_size / 2, 1);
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
                let margin = state.bias + state.weights.margin(example);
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
        let new_bias = (state.bias + gradient.0) + (state.gradient.0 * momentum);
        let new_weights = state.weights.apply_gradient(&state.gradient.1, momentum)
                                 .apply_gradient(&gradient.1, 1.0);
        let error = if count > 0 {
            total_error / f64::from(count)
        } else {
            0.0
        };
        State {
            bias: new_bias,
            weights: new_weights,
            gradient: gradient,
            error: error,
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
        let input = State {
            bias: 0.0,
            weights: <TestWeights as WeightsTrait<TestExample>>::new(),
            gradient: (0.0, <TestWeights as WeightsTrait<TestExample>>::new()),
            error: 0.0,
        };
        let mut step = Step::stochastic(1.0);
        let State { bias: _, weights: _, gradient: _, error } = step.eval(&problem, 0.5, 0.0, input);
        expect!(error).to(be_close_to(1.0).delta(0.1));
    }
}
