use std::cmp;

use example::linear::Trait as ExampleTrait;
use heuristic::linear::Trait as HeuristicTrait;
use model::binary::linear::optimizable::Trait as ModelTrait;
use optimizer::linear::Trait;
use policy::linear::Trait as PolicyTrait;
use step::linear::Trait as StepTrait;

use error::linear::Error;
use policy::Action;

pub struct Optimizer<H, S> {
    batch_size: usize,
    heuristic: H,
    step: S,
}

impl<H, S> Optimizer<H, S> {
    #[inline]
    pub fn stochastic(heuristic: H, step: S) -> Self {
        Optimizer::mini_batch(1, heuristic, step)
    }

    #[inline]
    pub fn batch(heuristic: H, step: S) -> Self {
        Optimizer::mini_batch(usize::max_value(), heuristic, step)
    }

    #[inline]
    pub fn mini_batch(batch_size: usize, heuristic: H, step: S) -> Self {
        Optimizer {
            batch_size: batch_size,
            heuristic: heuristic,
            step: step,
        }
    }
}

impl<H, S, M> Trait<M> for Optimizer<H, S>
    where H: HeuristicTrait,
          S: StepTrait<M>,
          M: ModelTrait,
          M::Example: ExampleTrait
{
    fn optimize<F>(&mut self, mut model: M, mut policy: F) -> Result<M, Error>
        where F: PolicyTrait<M>
    {
        for _ in 1.. {
            let sample_count = cmp::max(self.batch_size / 2, 1);
            let choices = self.heuristic.apply(&model, sample_count);
            let (error, gradient) = try!(self.step.eval(&model, choices));
            match policy.eval(&model, gradient, error) {
                Action::Continue(gradient) => {
                    model.update(gradient);
                }
                Action::Stop => break,
            }
        }
        Ok(model)
    }
}

#[cfg(test)]
mod test {
    use expectest::prelude::*;

    use super::*;

    use std::iter::FromIterator;

    use example::linear::Trait as ExampleTrait;
    use model::binary::linear::optimizable::Trait as ModelTrait;
    use optimizer::linear::Trait;
    use step::linear::Trait as StepTrait;

    use error::linear::Error;
    use gradient::linear::Gradient;
    use heuristic::linear::Choices;
    use heuristic::linear::random::Heuristic;
    use model::binary::linear::borrowed::Model;
    use policy::linear::constant::Policy;
    use problem::binary::owned::Problem;
    use vector::dense::Vector;

    type TestExample = Vector<f64>;
    type TestWeights = Vector<f64>;

    struct DummyStep;

    impl<M> StepTrait<M> for DummyStep
        where M: ModelTrait,
              M::Example: ExampleTrait
    {
        fn eval(&mut self,
                _model: &M,
                _choices: Choices<M::Identifier>)
                -> Result<(f64, Gradient<M::Example>), Error> {
            Ok((0.0, Gradient::default()))
        }
    }

    #[test]
    fn optimize() {
        let positives = vec![
            dense_vec![1.0, 1.0],
        ];
        let negatives = vec![
            dense_vec![0.0, 0.0],
            dense_vec![0.0, 1.0],
            dense_vec![1.0, 0.0],
        ];
        let max_eta = 0.1;
        let max_epochs = 10;
        let problem = Problem::new(positives, negatives);
        let model = Model::default(&problem);
        let heuristic = Heuristic::default();
        let step = DummyStep {};
        let policy = Policy::new(max_eta, max_epochs);
        let mut optimizer = Optimizer::stochastic(heuristic, step);
        let result = optimizer.optimize(model, policy);
        expect!(result).to(be_ok());
    }
}
