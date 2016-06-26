pub mod step;

use itertools::Itertools;
use itertools::FoldWhile::{Continue, Done};

use example::linear::Trait as LinearExampleTrait;
use weights::Trait as LinearExampleWeightsTrait;
use model::binary::linear::Trait as ModelTrait;
use problem::binary::Trait as BinaryProblemTrait;
use solver::linear::perceptron::step::Trait as StepTrait;
use solver::linear::Trait;
use policy::linear::Trait as LinearPolicyTrait;

use policy::Action;
use solver::linear::{Error, Input};
use model::binary::linear::owned::Model as OwnedModel;

pub struct Solver<S> {
    step: S,
}

impl<S> Solver<S> {
    pub fn new(step: S) -> Solver<S> {
        Solver { step: step }
    }
}

impl<S, P> Trait<P> for Solver<S>
    where S: StepTrait<P>,
          P: BinaryProblemTrait,
          P::Example: LinearExampleTrait
{
    fn solve<F>(&mut self, input: Input<P>, mut policy: F) -> Result<OwnedModel<P::Example>, Error>
        where F: LinearPolicyTrait<OwnedModel<P::Example>>
    {
        let initial_model = OwnedModel::new();
        let epochs = 1..(input.max_epochs + 1);
        let final_model = epochs.fold_while(initial_model, |current_model, _epoch| {
            let (error, gradient) = self.step.eval(input.problem, &current_model);
            match policy(&current_model, gradient, error) {
                Action::Continue(gradient) => {
                    let current_bias = current_model.bias();
                    let current_weights = current_model.weights().clone();
                    let new_bias = current_bias + gradient.bias;
                    let new_weights = current_weights.apply_gradient(&gradient.weights);
                    let new_model = current_model.update(new_bias, new_weights);
                    Continue(new_model)
                }
                Action::Stop => Done(current_model),
            }
        });
        Ok(final_model)
    }
}

#[cfg(test)]
mod test {
    use expectest::prelude::*;

    use super::*;

    use std::iter::FromIterator;

    use example::linear::Trait as LinearExampleTrait;
    use problem::binary::Trait as BinaryProblemTrait;
    use solver::linear::perceptron::step::Trait as StepTrait;
    use solver::linear::Trait;

    use vector::dense::Example;
    use problem::binary::owned::Problem;
    use model::binary::linear::owned::Model as OwnedModel;

    use policy::Action;
    use solver::linear::{Error, Input};
    use gradient::linear::Gradient;

    type TestExample = Example<f64>;
    type TestWeights = Example<f64>;

    struct DummyStep {

    }

    impl<P> StepTrait<P> for DummyStep
        where P: BinaryProblemTrait,
              P::Example: LinearExampleTrait
    {
        fn eval(&mut self,
                _problem: &P,
                _model: &OwnedModel<P::Example>)
                -> (f64, Gradient<OwnedModel<P::Example>>) {
            (0.0, Gradient::default())
        }
    }

    #[test]
    fn solve() {
        type E = Example<f64>;
        type M = OwnedModel<E>;
        type W = <E as LinearExampleTrait>::Weights;
        type G = Gradient<M>;

        let positives = vec![
            dense_vec![1.0, 1.0],
        ];
        let negatives = vec![
            dense_vec![0.0, 0.0],
            dense_vec![0.0, 1.0],
            dense_vec![1.0, 0.0],
        ];
        let problem = Problem::new(positives, negatives);
        let step = DummyStep {};
        let mut solver = Solver::new(step);
        let max_epochs = 10;
        let mut epoch = 0;
        let result: Result<M, Error> = solver.solve(Input {
                                                        max_epochs: max_epochs,
                                                        problem: &problem,
                                                    },
                                                    |_model: &M, mut gradient: G, _error: f64| {
            epoch += 1;
            let c: f64 = (epoch as u32).into();
            let m: f64 = (max_epochs as u32).into();
            let max_eta = 0.1;
            let eta = max_eta * 1.0 - (c / m);
            gradient.bias *= eta;
            gradient.weights *= eta;
            Action::Continue(gradient)
        });
        expect!(result).to(be_ok());
    }
}
