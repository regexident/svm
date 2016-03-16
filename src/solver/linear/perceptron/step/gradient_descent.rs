use example::vector::linear::Trait as LinearExampleTrait;
use example_set::Trait as ExampleSetTrait;
use example::vector::linear::weights::Trait as LinearExampleWeightsTrait;
use problem::binary::Trait as BinaryProblemTrait;
use model::binary::linear::Trait as BinaryLinearModelTrait;

use super::{Input, Output, Trait as StepTrait};

use label::binary::Label as BinaryLabel;
use solver::linear::perceptron::step::Delta;

use std::cmp;
use rand;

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

impl StepTrait for Step {
    fn eval<'a, P, M>(&mut self, input: Input<'a, P, M>) -> Output<'a, P, M>
    where P: BinaryProblemTrait<Example=M::Example>,
          M: BinaryLinearModelTrait,
          P::Example: LinearExampleTrait {
        let sample_count = cmp::max(self.batch_size / 2, 1);
        let problem = input.problem;
        let eta = input.eta;
        let positive_set = problem.example_set(&BinaryLabel::Positive);
        let negative_set = problem.example_set(&BinaryLabel::Negative);
        let positive_batch = rand::sample(&mut self.rng, positive_set.identifiers(), sample_count);
        let negative_batch = rand::sample(&mut self.rng, negative_set.identifiers(), sample_count);
        let positives = positive_batch.into_iter().map(|identifier| {
            (1.0, positive_set.get(identifier))
        });
        let negatives = negative_batch.into_iter().map(|identifier| {
            (-1.0, negative_set.get(identifier))
        });
        let (bias, weights) = input.model.into_tuple();
        let results = positives.chain(negatives).filter_map(|(expected, example)| {
            let margin = bias + weights.margin(example);
            if (expected * margin) <= self.c {
                let delta = expected - margin;
                Some((expected, delta, example))
            } else {
                None
            }
        });
        let mut count = 0;
        let mut total_error = 0.0;
        let mut bias_delta = 0.0;
        let mut weights_delta = <M::Weights as LinearExampleWeightsTrait<M::Example>>::new();
        for (expected, delta, example) in results {
            bias_delta += eta * expected;
            weights_delta = weights_delta.apply_example(example, eta * expected);
            total_error += delta.abs();
            count += 1;
        }
        let new_bias = (bias + bias_delta) + (input.delta.bias * input.momentum);
        let new_weights = weights.clone().apply_gradient(&weights_delta, 1.0)
                                         .apply_gradient(&input.delta.weights, input.momentum);
        let delta = Delta { bias: bias_delta, weights: weights_delta };
        let error = if count > 0 { total_error / f64::from(count)} else { 0.0 };
        let epoch = input.epoch;
        let model = M::new(new_bias, new_weights);
        Output {
            error: error,
            epoch: epoch,
            problem: problem,
            model: model,
            delta: delta,
        }
    }
}

#[cfg(test)]
mod test {
    use expectest::prelude::*;

    use super::*;

    use std::iter::FromIterator;

    use solver::linear::perceptron::step::{Trait, Input, Delta, Output};
    use example::vector::linear::weights::Trait as WeightsTrait;
    use model::binary::linear::Trait as ModelTrait;

    use example::vector::dense::Example;
    use example_set::owned::ExampleSet;
    use problem::binary::owned::Problem;
    use model::binary::linear::owned::Model;

    type TestExample = Example<f64>;
    type TestWeights = Example<f64>;

    #[test]
    fn solve() {
        let positive_set = ExampleSet::new(vec![dense_vec![0.0, 0.1, 0.2]]);
        let negative_set = ExampleSet::new(vec![dense_vec![-0.0, -0.1, -0.2]]);
        let problem = Problem::new(positive_set, negative_set);
        let model = Model::new(0.0, <TestWeights as WeightsTrait<TestExample>>::new());
        let delta = Delta {
            bias: 0.0,
            weights: <TestWeights as WeightsTrait<TestExample>>::new()
        };
        let input = Input {
            eta: 0.5,
            momentum: 0.0,
            epoch: 0,
            problem: &problem,
            model: model,
            delta: delta
        };
        let mut step = Step::stochastic(1.0);
        let Output { error, epoch: _, problem: _, model: _, delta: _ } = step.eval(input);
        expect!(error).to(be_close_to(1.0).delta(0.1));
    }
}
