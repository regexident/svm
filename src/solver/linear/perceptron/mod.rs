pub mod step;

use std::f64;

use example::linear::Trait as LinearExampleTrait;
use example::linear::weights::Trait as LinearExampleWeightsTrait;
use problem::binary::Trait as BinaryProblemTrait;
use solver::linear::perceptron::step::{Trait as StepTrait, Input as StepInput,
                                       Output as StepOutput};
use solver::linear::{Action, Error, Trait, Input, Output};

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
    type State = StepOutput<P>;
    fn solve<F>(&mut self, input: Input<P>, mut callback: F) -> Result<Output<<P::Example as LinearExampleTrait>::Weights>, Error>
        where F: FnMut(&Self::State) -> Action
    {
        let mut output = StepOutput {
            error: f64::INFINITY,
            epoch: 0,
            problem: input.problem,
            bias: 0.0,
            weights: <P::Example as LinearExampleTrait>::Weights::new(),
            gradient: (0.0, <P::Example as LinearExampleTrait>::Weights::new()),
        };
        for epoch in 1..(input.epochs + 1) {
            let action = callback(&output);
            match action {
                Action::Continue { eta, momentum } => {
                    output = self.step.eval(StepInput {
                        eta: eta,
                        momentum: momentum,
                        epoch: epoch,
                        problem: output.problem,
                        bias: output.bias,
                        weights: output.weights,
                        gradient: output.gradient,
                    });
                }
                Action::Stop => {
                    break;
                }
            }
        }
        Ok(Output {
            epoch: output.epoch,
            bias: output.bias,
            weights: output.weights,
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
    use solver::linear::perceptron::step::{Input as StepInput, Output as StepOutput};
    use solver::linear::{Trait as SolverTrait, Input as SolverInput, Output as SolverOutput, Error as SolverError};

    type TestExample = Example<f64>;
    type TestWeights = Example<f64>;

    struct DummyStep(f64);

    impl<P> StepTrait<P> for DummyStep
        where P: BinaryProblemTrait,
              P::Example: LinearExampleTrait
{
        fn eval(&mut self, input: StepInput<P>) -> StepOutput<P> {
            self.0 *= 0.75;
            StepOutput {
                error: self.0,
                epoch: input.epoch,
                problem: input.problem,
                bias: input.bias,
                weights: input.weights,
                gradient: input.gradient,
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
                epochs: max_epochs,
                problem: problem,
            }, |state| {
                let c: f64 = (state.epoch as u32).into();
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
