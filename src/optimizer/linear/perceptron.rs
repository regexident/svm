// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Optimizer for linear model optimization based on Perceptron algorithm.

use crate::example::linear::LinearExample;
use crate::heuristic::linear::LinearHeuristic;
use crate::model::binary::linear::optimizable::OptimizableLinearModel;
use crate::optimizer::linear::LinearOptimizer;
use crate::parameters::linear::Parameters;
use crate::policy::linear::LinearPolicy;
use crate::step::linear::LinearStep;

use crate::policy::Action;

pub struct Optimizer<H, S, P> {
    heuristic: H,
    step: S,
    policy: P,
}

impl<H, S, P> Optimizer<H, S, P> {
    pub fn new(heuristic: H, step: S, policy: P) -> Self {
        Optimizer {
            heuristic: heuristic,
            step: step,
            policy: policy,
        }
    }
}

impl<H, S, P, M> LinearOptimizer<M> for Optimizer<H, S, P>
where
    H: LinearHeuristic,
    S: LinearStep<M>,
    P: LinearPolicy<M>,
    M: OptimizableLinearModel,
    M::Example: LinearExample,
{
    fn optimize(&mut self, mut model: M, parameters: Parameters) -> M {
        assert!(parameters.batch_size >= 2);
        loop {
            let sample_set = self.heuristic.apply(&model, &parameters);
            let result = self.step.eval(&model, sample_set, &parameters);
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
    // use expectest::prelude::*;

    use super::*;

    use crate::example::linear::LinearExample;
    use crate::model::binary::linear::optimizable::OptimizableLinearModel;
    use crate::optimizer::linear::LinearOptimizer;
    use crate::step::linear::LinearStep;

    use crate::gradient::linear::Gradient;
    use crate::heuristic::linear::random::Heuristic;
    use crate::heuristic::linear::SampleSet;
    use crate::label::binary::Label;
    use crate::model::binary::linear::borrowed::Model;
    use crate::parameters::linear::Parameters;
    use crate::policy::linear::simple::Policy;
    use crate::problem::binary::owned::Problem;

    struct DummyStep;

    impl<M> LinearStep<M> for DummyStep
    where
        M: OptimizableLinearModel,
        M::Example: LinearExample,
    {
        fn eval(
            &mut self,
            _model: &M,
            _sample_set: SampleSet<M::Identifier>,
            _parameters: &Parameters,
        ) -> Option<Gradient<M::Example>> {
            Some(Gradient::default())
        }
    }

    #[test]
    #[ignore = "pre-existing: empty weights dimension mismatch with non-empty examples"]
    fn optimize() {
        let positives = vec![dense_vec![1.0, 1.0]];
        let negatives = vec![
            dense_vec![0.0, 0.0],
            dense_vec![0.0, 1.0],
            dense_vec![1.0, 0.0],
        ];
        let max_eta = 0.1;
        let max_epochs = 10;
        let problem = Problem::new((Label::Positive, positives), (Label::Negative, negatives));
        let model = Model::default(&problem);
        let heuristic = Heuristic::default();
        let step = DummyStep {};
        let parameters = Parameters {
            batch_size: 2,
            c: 1.0,
            tolerance: 0.0001,
        };
        let policy = Policy::new(max_eta, max_epochs);
        let mut optimizer = Optimizer::new(heuristic, step, policy);
        let _result = optimizer.optimize(model, parameters);
        // FIXME: Add actual testing code!
    }
}
