// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Optimizer for linear model optimization based on Perceptron algorithm.

use crate::example::linear::LinearExample;
use crate::heuristic::linear::LinearHeuristic;
use crate::model::binary::linear::optimizable::OptimizableLinearModel;
use crate::optimizer::linear::LinearOptimizer;
use crate::parameters::linear::LinearParameters;
use crate::policy::linear::LinearPolicy;
use crate::step::linear::LinearStep;

use crate::policy::Action;

pub struct PerceptronOptimizer<H, S, P> {
    heuristic: H,
    step: S,
    policy: P,
}

impl<H, S, P> PerceptronOptimizer<H, S, P> {
    pub fn new(heuristic: H, step: S, policy: P) -> Self {
        PerceptronOptimizer {
            heuristic,
            step,
            policy,
        }
    }
}

impl<H, S, P, M> LinearOptimizer<M> for PerceptronOptimizer<H, S, P>
where
    H: LinearHeuristic,
    S: LinearStep<M>,
    P: LinearPolicy<M>,
    M: OptimizableLinearModel,
    M::Example: LinearExample,
{
    fn optimize(&mut self, mut model: M, parameters: LinearParameters) -> M {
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

    use crate::gradient::linear::LinearGradient;
    use crate::heuristic::linear::LinearSampleSet;
    use crate::heuristic::linear::random::RandomHeuristic;
    use crate::label::binary::Label;
    use crate::model::binary::linear::borrowed::BorrowedLinearBinaryModel;
    use crate::parameters::linear::LinearParameters;
    use crate::policy::linear::simple::SimpleLinearPolicy;
    use crate::problem::binary::owned::OwnedBinaryProblem;

    struct DummyStep;

    impl<M> LinearStep<M> for DummyStep
    where
        M: OptimizableLinearModel,
        M::Example: LinearExample,
    {
        fn eval(
            &mut self,
            _model: &M,
            _sample_set: LinearSampleSet<M::Identifier>,
            _parameters: &LinearParameters,
        ) -> Option<LinearGradient<M::Example>> {
            Some(LinearGradient::default())
        }
    }

    #[test]
    fn optimize() {
        let positives = vec![dense_vec![1.0, 1.0]];
        let negatives = vec![
            dense_vec![0.0, 0.0],
            dense_vec![0.0, 1.0],
            dense_vec![1.0, 0.0],
        ];
        let max_eta = 0.1;
        let max_epochs = 10;
        let problem =
            OwnedBinaryProblem::new((Label::Positive, positives), (Label::Negative, negatives));
        let model = BorrowedLinearBinaryModel::default(&problem);
        let heuristic = RandomHeuristic;
        let step = DummyStep {};
        let parameters = LinearParameters::new(2, 1.0, 0.0001).unwrap();
        let policy = SimpleLinearPolicy::new(max_eta, max_epochs);
        let mut optimizer = PerceptronOptimizer::new(heuristic, step, policy);
        let _result = optimizer.optimize(model, parameters);
    }
}
