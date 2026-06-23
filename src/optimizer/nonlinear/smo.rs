// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

use crate::example::nonlinear::NonlinearExample;
use crate::heuristic::nonlinear::Heuristic;
use crate::model::binary::nonlinear::optimizable::OptimizableModel;

use crate::parameters::nonlinear::NonlinearParameters;
use crate::policy::Action;
use crate::policy::nonlinear::Policy;
use crate::step::nonlinear::Step;

pub struct SmoOptimizer<H, S, P> {
    heuristic: H,
    step: S,
    policy: P,
}

impl<H, S, P> SmoOptimizer<H, S, P> {
    pub fn new(heuristic: H, step: S, policy: P) -> Self {
        SmoOptimizer {
            heuristic,
            step,
            policy,
        }
    }
}

impl<H, S, P, M> super::Optimizer<M> for SmoOptimizer<H, S, P>
where
    H: Heuristic<M>,
    S: Step<M>,
    P: Policy<M>,
    M: OptimizableModel,
    M::Example: NonlinearExample,
{
    fn optimize(&mut self, mut model: M, parameters: NonlinearParameters) -> M {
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

    use super::super::Optimizer as _;
    use crate::model::binary::BinaryModel;

    use crate::cache::hashmap::HashMapCache;
    use crate::heuristic::nonlinear::simple::SimpleHeuristic;
    use crate::kernel::rbf::RbfKernel;
    use crate::label::binary::Label;
    use crate::model::binary::nonlinear::borrowed::BorrowedNonlinearBinaryModel;
    use crate::parameters::nonlinear::NonlinearParameters;
    use crate::policy::nonlinear::simple::SimpleNonlinearPolicy;
    use crate::problem::binary::owned::OwnedBinaryProblem;
    use crate::step::nonlinear::smo::SmoStep;

    #[test]
    fn optimize() {
        let positives = vec![
            dense_vec![-0.4326, 1.1909],
            dense_vec![3.0000, 4.0000],
            dense_vec![0.1253, -0.0376],
            dense_vec![0.2877, 0.3273],
            dense_vec![-1.1465, 0.1746],
        ];
        let negatives = vec![
            dense_vec![1.8133, 2.1139],
            dense_vec![2.7258, 3.0668],
            dense_vec![1.4117, 2.0593],
            dense_vec![4.1832, 1.9044],
            dense_vec![1.8636, 1.1677],
        ];
        let max_passes = 100;
        let problem = OwnedBinaryProblem::new(
            (Label::Positive, positives.clone()),
            (Label::Negative, negatives.clone()),
        );
        let kernel = RbfKernel::new(0.5);
        let model = BorrowedNonlinearBinaryModel::default(&problem, kernel);
        let heuristic = SimpleHeuristic::default();
        let cache = HashMapCache::default();
        let step = SmoStep::new(cache);
        let parameters = NonlinearParameters::new(2, 1.0, 0.0001).unwrap();
        let policy = SimpleNonlinearPolicy::new(max_passes);
        let mut optimizer = SmoOptimizer::new(heuristic, step, policy);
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
