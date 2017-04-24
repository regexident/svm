// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

use example::nonlinear::Trait as ExampleTrait;
use heuristic::nonlinear::Trait as HeuristicTrait;
use model::binary::nonlinear::optimizable::Trait as ModelTrait;
use optimizer::nonlinear::Trait;

use parameters::nonlinear::Parameters;
use policy::Action;
use policy::nonlinear::Trait as PolicyTrait;
use step::nonlinear::Trait as StepTrait;

pub struct Optimizer<H, S, P> {
    heuristic: H,
    step: S,
    policy: P,
}

impl<H, S, P> Optimizer<H, S, P> {
    #[cfg_attr(feature="inline_it", inline)]
    pub fn new(heuristic: H, step: S, policy: P) -> Self {
        Optimizer {
            heuristic: heuristic,
            step: step,
            policy: policy,
        }
    }
}

impl<H, S, P, M> Trait<M> for Optimizer<H, S, P>
    where H: HeuristicTrait<M>,
          S: StepTrait<M>,
          P: PolicyTrait<M>,
          M: ModelTrait,
          M::Example: ExampleTrait
{
    #[cfg_attr(feature="flame_it", flame)]
    fn optimize(&mut self, mut model: M, parameters: Parameters) -> M {
        loop {
            let sample_set = self.heuristic.apply(&model, &parameters);
            let result =
                sample_set.and_then(|sample_set| self.step.eval(&model, sample_set, &parameters));
            match self.policy.eval(&model, result) {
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

    use model::binary::Trait as ModelTrait;
    use optimizer::nonlinear::Trait;

    use cache::hashmap::Cache;
    use heuristic::nonlinear::simple::Heuristic;
    use kernel::rbf::Kernel;
    use label::binary::Label;
    use model::binary::nonlinear::borrowed::Model;
    use parameters::nonlinear::Parameters;
    use policy::nonlinear::simple::Policy;
    use problem::binary::owned::Problem;
    use step::nonlinear::smo::Step;
    use vectors::DenseVector;

    #[test]
    fn optimize() {
        let positives = vec![dense_vec![-0.4326, 1.1909],
                             dense_vec![3.0000, 4.0000],
                             dense_vec![0.1253, -0.0376],
                             dense_vec![0.2877, 0.3273],
                             dense_vec![-1.1465, 0.1746]];
        let negatives = vec![dense_vec![1.8133, 2.1139],
                             dense_vec![2.7258, 3.0668],
                             dense_vec![1.4117, 2.0593],
                             dense_vec![4.1832, 1.9044],
                             dense_vec![1.8636, 1.1677]];
        let max_passes = 100;
        let problem = Problem::new((Label::Positive, positives.clone()),
                                   (Label::Negative, negatives.clone()));
        let kernel = Kernel::new(0.5);
        let model = Model::default(&problem, kernel);
        let heuristic = Heuristic::default();
        let cache = Cache::default();
        let step = Step::new(cache);
        let parameters = Parameters {
            c: 1.0,
            tolerance: 0.0001,
        };
        let policy = Policy::new(max_passes);
        let mut optimizer = Optimizer::new(heuristic, step, policy);
        let result = optimizer.optimize(model, parameters);

        for positive in positives {
            let (label, _) = result.predict(&positive);
            expect!(*label).to(be_equal_to(Label::Positive));
        }
        for negative in negatives {
            let (label, _) = result.predict(&negative);
            expect!(*label).to(be_equal_to(Label::Negative));
        }
    }
}
