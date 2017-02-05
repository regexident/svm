use example::nonlinear::Trait as ExampleTrait;
use heuristic::nonlinear::Trait as HeuristicTrait;
use model::binary::nonlinear::optimizable::Trait as ModelTrait;
use optimizer::nonlinear::Trait;

use optimizer::nonlinear::Parameters;
use policy::Action;
use policy::nonlinear::Trait as PolicyTrait;
use step::nonlinear::Trait as StepTrait;

pub struct Optimizer<H, S> {
    heuristic: H,
    step: S,
    parameters: Parameters,
}

impl<H, S> Optimizer<H, S> {
    #[inline]
    pub fn new(heuristic: H, step: S, parameters: Parameters) -> Self {
        Optimizer {
            heuristic: heuristic,
            step: step,
            parameters: parameters,
        }
    }
}

impl<M, H, S> Trait<M> for Optimizer<H, S>
    where M: ModelTrait,
          M::Example: ExampleTrait,
          H: HeuristicTrait,
          S: StepTrait<M>
{
    fn optimize<F>(&mut self, mut model: M, mut policy: F) -> M
        where F: PolicyTrait<M>
    {
        loop {
            let choices = self.heuristic.apply(&model, &self.parameters);
            let result =
                choices.and_then(|choices| self.step.eval(&model, choices, &self.parameters));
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

    use example::nonlinear::Trait as ExampleTrait;
    use model::binary::Trait as ModelTrait;
    use model::binary::nonlinear::optimizable::Trait as OptimizableModelTrait;
    use optimizer::nonlinear::Trait;
    use step::nonlinear::Trait as StepTrait;

    use cache::hashmap::Cache;
    use gradient::nonlinear::Gradient;
    use heuristic::nonlinear::Choices;
    use heuristic::nonlinear::simple::Heuristic;
    use kernel::rbf::Kernel;
    use label::binary::Label;
    use model::binary::nonlinear::borrowed::Model;
    use optimizer::nonlinear::Parameters;
    use policy::nonlinear::simple::Policy;
    use problem::binary::owned::Problem;
    use step::nonlinear::smo::Step;
    use vector::dense::Vector;

    #[test]
    fn optimize() {
        let positives = vec![
            dense_vec![-0.4326,  1.1909],
            dense_vec![ 3.0000,  4.0000],
            dense_vec![ 0.1253, -0.0376],
            dense_vec![ 0.2877,  0.3273],
            dense_vec![-1.1465,  0.1746],
        ];
        let negatives = vec![
            dense_vec![1.8133, 2.1139],
            dense_vec![2.7258, 3.0668],
            dense_vec![1.4117, 2.0593],
            dense_vec![4.1832, 1.9044],
            dense_vec![1.8636, 1.1677],
        ];
        let max_passes = 100;
        let problem = Problem::new(positives.clone(), negatives.clone());
        let kernel = Kernel::new(0.5);
        let model = Model::default(&problem, kernel);
        let heuristic = Heuristic::default();
        let cache = Cache::new();
        let step = Step::new(cache);
        let parameters = Parameters {
            c: 1.0,
            tolerance: 0.0001,
        };
        let policy = Policy::new(max_passes);
        let mut optimizer = Optimizer::new(heuristic, step, parameters);
        let result = optimizer.optimize(model, policy);

        for positive in positives {
            let (label, _) = result.predict(&positive);
            expect!(label).to(be_equal_to(Label::Positive));
        }
        for negative in negatives {
            let (label, _) = result.predict(&negative);
            expect!(label).to(be_equal_to(Label::Negative));
        }
    }
}
