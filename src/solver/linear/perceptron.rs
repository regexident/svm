use itertools::Itertools;
use itertools::FoldWhile::{Continue, Done};

use example::linear::Trait as ExampleTrait;
use weights::Trait as WeightsTrait;
use model::binary::Trait as ModelTrait;
use model::binary::linear::Trait as LinearModelTrait;
use problem::binary::Trait as ProblemTrait;
use step::linear::Trait as StepTrait;
use solver::linear::Trait;
use policy::linear::Trait as PolicyTrait;

use policy::Action;
use solver::linear::{Error, Input};

pub struct Solver<S> {
    step: S,
}

impl<S> Solver<S> {
    pub fn new(step: S) -> Solver<S> {
        Solver { step: step }
    }
}

impl<S, P, M> Trait<P, M> for Solver<S>
    where S: StepTrait<P, M>,
          P: ProblemTrait,
          P::Example: ExampleTrait,
          M: ModelTrait<P::Example> + LinearModelTrait<Example = P::Example>
{
    fn solve<F>(&mut self, input: Input<P>, mut policy: F) -> Result<M, Error>
        where F: PolicyTrait<M>
    {
        let initial_model = M::default();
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

    use example::linear::Trait as ExampleTrait;
    use problem::binary::Trait as ProblemTrait;
    use model::binary::Trait as ModelTrait;
    use model::binary::linear::Trait as LinearModelTrait;
    use step::linear::Trait as StepTrait;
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

    impl<P, M> StepTrait<P, M> for DummyStep
        where P: ProblemTrait,
              P::Example: ExampleTrait,
              M: ModelTrait<P::Example> + LinearModelTrait<Example = P::Example>
    {
        fn eval(&mut self, _problem: &P, _model: &M) -> (f64, Gradient<M>) {
            (0.0, Gradient::default())
        }
    }

    #[test]
    fn solve() {
        type E = Example<f64>;
        type M = OwnedModel<E>;
        type W = <E as ExampleTrait>::Weights;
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
