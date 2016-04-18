pub mod step;

use example::linear::Trait as LinearExampleTrait;
use example::linear::weights::Trait as LinearExampleWeightsTrait;
use problem::binary::Trait as BinaryProblemTrait;
use solver::linear::perceptron::step::{Trait as StepTrait};
use solver::linear::{Action, Error, Trait, Input, Output};

use itertools::Itertools;
use itertools::FoldWhile::{Continue, Done};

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
    fn solve<F>(&mut self, input: Input<P>, mut policy: F) -> Result<Output<P>, Error>
        where F: FnMut(&Output<P>, Output<P>, f64) -> Action<Output<P>>
    {
        let initial_state = Output {
            bias: 0.0,
            weights: <P::Example as LinearExampleTrait>::Weights::new(),
        };
        let epochs = 1..(input.max_epochs + 1);
        let final_state = epochs.fold_while(initial_state, |current_state, _epoch| {
            let (error, gradient) = self.step.eval(input.problem, &current_state);
            match policy(&current_state, gradient, error) {
                Action::Continue(gradient) => {
                    let new_state = Output {
                        bias: current_state.bias + gradient.bias,
                        weights: current_state.weights.apply_gradient(&gradient.weights),
                    };
                    Continue(new_state)
                }
                Action::Stop => {
                    Done(current_state)
                }
            }
        });
        Ok(Output {
            bias: final_state.bias,
            weights: final_state.weights,
        })
    }
}

#[cfg(test)]
mod test {
    use expectest::prelude::*;

    use super::*;

    use std::iter::FromIterator;

    use example::linear::Trait as LinearExampleTrait;
    use example::linear::weights::Trait as LinearExampleWeightsTrait;
    use problem::binary::Trait as BinaryProblemTrait;

    use example::vector::dense::Example;
    use problem::binary::owned::Problem;
    use solver::linear::Action as SolverAction;
    use solver::linear::perceptron::step::{Trait as StepTrait};

    use solver::linear::{Trait as SolverTrait, Input as SolverInput, Output as SolverOutput, Error as SolverError};

    type TestExample = Example<f64>;
    type TestWeights = Example<f64>;

    struct DummyStep(f64);

    impl<P> StepTrait<P> for DummyStep
        where P: BinaryProblemTrait,
              P::Example: LinearExampleTrait
{
        fn eval(&mut self, _problem: &P, state: &SolverOutput<P>) -> (f64, SolverOutput<P>) {
            self.0 *= 0.75;
            let &SolverOutput { ref bias, ref weights } = state;
            (self.0, SolverOutput {
                bias: bias.clone(),
                weights: weights.clone(),
            })
        }
    }

    #[test]
    fn solve() {
        let positives = vec![
            dense_vec![1.0, 1.0],
        ];
        let negatives = vec![
            dense_vec![0.0, 0.0],
            dense_vec![0.0, 1.0],
            dense_vec![1.0, 0.0],
        ];
        let problem = Problem::new(positives, negatives);
        let step = DummyStep(1.0);
        let mut solver = Solver::new(step);
        let max_epochs = 10;
        let mut epoch = 0;
        let result: Result<SolverOutput<Problem<Example<f64>>>, SolverError> =
            solver.solve(SolverInput {
                max_epochs: max_epochs,
                problem: &problem,
            }, |state, mut gradient, error| {
                epoch += 1;
                let c: f64 = (epoch as u32).into();
                let m: f64 = (max_epochs as u32).into();
                let eta = 1.0 - (c / m);
                // gradient.weights FIXME!!
                SolverAction::Continue(gradient)
            });
        expect!(result).to(be_ok());
    }
}
