use std::cmp;

use example::linear::Trait as ExampleTrait;
use heuristic::linear::Trait as HeuristicTrait;
use model::binary::linear::optimizable::Trait as ModelTrait;
use optimizer::linear::Parameters;
use optimizer::linear::Trait;
use policy::linear::Trait as PolicyTrait;
use step::linear::Trait as StepTrait;

use policy::Action;

pub struct Optimizer<H, S> {
    heuristic: H,
    step: S,
    parameters: Parameters,
}

impl<H, S> Optimizer<H, S> {
    #[inline]
    pub fn new(heuristic: H, step: S, parameters: Parameters) -> Self {
        assert!(parameters.batch_size >= 2);
        Optimizer {
            heuristic: heuristic,
            step: step,
            parameters: parameters,
        }
    }
}

impl<H, S, M> Trait<M> for Optimizer<H, S>
    where H: HeuristicTrait,
          S: StepTrait<M>,
          M: ModelTrait,
          M::Example: ExampleTrait
{
    fn optimize<F>(&mut self, mut model: M, mut policy: F) -> M
        where F: PolicyTrait<M>
    {
        for _ in 1.. {
            let choices = self.heuristic.apply(&model, &self.parameters);
            let result = self.step.eval(&model, choices, &self.parameters);
            match policy.eval(&model, result) {
                Action::Continue(Some(gradient)) => model.update(gradient),
                Action::Continue(None) => continue,
                Action::Stop => break,
            }
        }
        model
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

    use gradient::linear::Gradient;
    use heuristic::linear::Choices;
    use heuristic::linear::random::Heuristic;
    use model::binary::linear::borrowed::Model;
    use optimizer::linear::Parameters;
    use policy::linear::simple::Policy;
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
                _choices: Choices<M::Identifier>,
                _parameters: &Parameters)
                -> Option<Gradient<M::Example>> {
            Some(Gradient::default())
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
        let parameters = Parameters {
            batch_size: 2,
            c: 1.0,
            tolerance: 0.0001,
        };
        let policy = Policy::new(max_eta, max_epochs);
        let mut optimizer = Optimizer::new(heuristic, step, parameters);
        let result = optimizer.optimize(model, policy);
        // expect!(result).to(be_some());
        // FIXME!!
    }
}
