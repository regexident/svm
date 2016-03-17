use example::linear::Trait as LinearExampleTrait;
use example_set::Trait as ExampleSetTrait;
use example::linear::weights::Trait as LinearExampleWeightsTrait;
use problem::binary::Trait as BinaryProblemTrait;
use model::binary::linear::Trait as BinaryLinearModelTrait;

use label::binary::Label as BinaryLabel;

use std::cmp;
use rand;

pub struct Input<P, M>
    where P: BinaryProblemTrait<Example = M::Example>,
          M: BinaryLinearModelTrait,
          P::Example: LinearExampleTrait
{
    pub eta: f64,
    pub momentum: f64,
    pub epoch: usize,
    pub problem: P,
    pub model: M,
    pub delta: (f64, M::Weights),
}

pub struct Output<P, M>
    where P: BinaryProblemTrait<Example = M::Example>,
          M: BinaryLinearModelTrait,
          P::Example: LinearExampleTrait
{
    pub error: f64,
    pub epoch: usize,
    pub problem: P,
    pub model: M,
    pub delta: (f64, M::Weights),
}

pub trait Trait<P, M>
where P: BinaryProblemTrait<Example=M::Example>,
      M: BinaryLinearModelTrait,
      M::Example: LinearExampleTrait {
    fn eval(&mut self, input: Input<P, M>) -> Output<P, M>;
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

impl<P, M> Trait<P, M> for Step
    where P: BinaryProblemTrait<Example = M::Example>,
          M: BinaryLinearModelTrait,
          P::Example: LinearExampleTrait
{
    fn eval(&mut self, input: Input<P, M>) -> Output<P, M> {
        let sample_count = cmp::max(self.batch_size / 2, 1);
        let problem = input.problem;
        let eta = input.eta;
        let (bias, weights) = input.model.into_tuple();
        let zero_weights = <M::Weights as LinearExampleWeightsTrait<M::Example>>::new();
        let initial = (0, 0.0, (0.0, zero_weights));
        let (count, total_error, delta) = {
            let positive_set = problem.example_set(&BinaryLabel::Positive);
            let positive_batch = rand::sample(&mut self.rng,
                                              positive_set.identifiers(),
                                              sample_count);
            let positives = positive_batch.into_iter()
                                          .map(|identifier| (1.0, positive_set.get(&identifier)));
            let negative_set = problem.example_set(&BinaryLabel::Negative);
            let negative_batch = rand::sample(&mut self.rng,
                                              negative_set.identifiers(),
                                              sample_count);
            let negatives = negative_batch.into_iter()
                                          .map(|identifier| (-1.0, negative_set.get(&identifier)));
            let results = positives.chain(negatives).filter_map(|(expected, example)| {
                let margin = bias + weights.margin(example);
                if (expected * margin) <= self.c {
                    let delta = expected - margin;
                    Some((expected, delta, example))
                } else {
                    None
                }
            });
            results.fold(initial, |acc, result| {
                let (count, total_error, (bias, weights)) = acc;
                let (expected, delta, example) = result;
                let new_bias_delta = bias + eta * expected;
                let new_weights_delta = weights.apply_example(example, eta * expected);
                (count + 1,
                 total_error + delta.abs(),
                 (new_bias_delta, new_weights_delta))
            })
        };
        let new_bias = (bias + delta.0) + (input.delta.0 * input.momentum);
        let new_weights = weights.clone()
                                 .apply_gradient(&delta.1, 1.0)
                                 .apply_gradient(&input.delta.1, input.momentum);
        let error = if count > 0 {
            total_error / f64::from(count)
        } else {
            0.0
        };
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

    use example::linear::weights::Trait as WeightsTrait;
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
        let delta = (0.0, <TestWeights as WeightsTrait<TestExample>>::new());
        let input = Input {
            eta: 0.5,
            momentum: 0.0,
            epoch: 0,
            problem: problem,
            model: model,
            delta: delta,
        };
        let mut step = Step::stochastic(1.0);
        let Output { error, epoch: _, problem: _, model: _, delta: _ } = step.eval(input);
        expect!(error).to(be_close_to(1.0).delta(0.1));
    }
}
