pub mod step;

use std::f64;

use example::linear::Trait as LinearExampleTrait;
use example::linear::weights::Trait as LinearExampleWeightsTrait;
use problem::binary::Trait as BinaryProblemTrait;
use solver::linear::perceptron::step::{Trait as StepTrait, State as StepState};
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
    type State = StepState<P>;
    fn solve<F>(&mut self, input: Input<P>, mut callback: F) -> Result<Output<<P::Example as LinearExampleTrait>::Weights>, Error>
        where F: FnMut(usize, &Self::State) -> Action
    {
        let initial_state = StepState {
            bias: 0.0,
            weights: <P::Example as LinearExampleTrait>::Weights::new(),
            gradient: (0.0, <P::Example as LinearExampleTrait>::Weights::new()),
            error: f64::INFINITY,
        };
        let epochs = 1..(input.max_epochs + 1);
        let (epochs, final_state) = epochs.fold_while((0, initial_state), |(_, state), epoch| {
            match callback(epoch, &state) {
                Action::Continue { eta, momentum } => {
                    let new_state = self.step.eval(input.problem, eta, momentum, state);
                    Continue((epoch, new_state))
                }
                Action::Stop => {
                    Done((epoch, state))
                }
            }
        });
        Ok(Output {
            epochs: epochs,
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

    use solver::linear::perceptron::step::Trait as StepTrait;
    use example::linear::Trait as LinearExampleTrait;
    use example::linear::weights::Trait as LinearExampleWeightsTrait;
    use problem::binary::Trait as BinaryProblemTrait;

    use example::vector::dense::Example;
    use problem::binary::owned::Problem;
    use solver::linear::Action as SolverAction;
    use solver::linear::perceptron::step::State as StepState;
    use solver::linear::{Trait as SolverTrait, Input as SolverInput, Output as SolverOutput, Error as SolverError};

    type TestExample = Example<f64>;
    type TestWeights = Example<f64>;

    struct DummyStep(f64);

    impl<P> StepTrait<P> for DummyStep
        where P: BinaryProblemTrait,
              P::Example: LinearExampleTrait
{
        fn eval(&mut self, _: &P, _: f64, _: f64, state: StepState<P>) -> StepState<P> {
            self.0 *= 0.75;
            StepState {
                bias: state.bias,
                weights: state.weights,
                gradient: state.gradient,
                error: self.0,
            }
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
        let result: Result<SolverOutput<Example<f64>>, SolverError> =
            solver.solve(SolverInput {
                max_epochs: max_epochs,
                problem: &problem,
            }, |epoch, _| {
                let c: f64 = (epoch as u32).into();
                let m: f64 = (max_epochs as u32).into();
                let eta = 1.0 - (c / m);
                let momentum = 0.0;
                SolverAction::Continue {
                    eta: eta,
                    momentum: momentum,
                }
            });
        expect!(result).to(be_ok());
    }
}
