pub mod step;

use std::f64;

use example::linear::Trait as LinearExampleTrait;
use example::linear::weights::Trait as LinearExampleWeightsTrait;
use problem::binary::Trait as BinaryProblemTrait;
use solver::linear::perceptron::step::{Trait as StepTrait, Input as StepInput,
                                       Output as StepOutput};
use model::binary::linear::Trait as BinaryLinearModelTrait;
use solver::linear::{Action, Error, Trait, Input, Output};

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
          P: BinaryProblemTrait<Example = M::Example>,
          M::Example: LinearExampleTrait,
          M: BinaryLinearModelTrait
{
    type State = StepOutput<P, M>;
    fn solve<F>(&mut self, input: Input<P>, mut callback: F) -> Result<Output<M>, Error>
        where F: FnMut(&Self::State) -> Action
    {
        let initial_model = M::new(0.0, <M::Weights as LinearExampleWeightsTrait<M::Example>>::new());
        let initial_delta = (0.0, <M::Weights as LinearExampleWeightsTrait<M::Example>>::new());
        let mut output = StepOutput {
            error: f64::INFINITY,
            epoch: 0,
            problem: input.problem,
            model: initial_model,
            delta: initial_delta,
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
                        model: output.model,
                        delta: output.delta,
                    });
                }
                Action::Stop => {
                    break;
                }
            }
        }
        Ok(Output {
            epochs: output.epoch,
            model: output.model,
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
    use model::binary::linear::Trait as BinaryLinearModelTrait;

    use example::vector::dense::Example;
    use example_set::owned::ExampleSet;
    use problem::binary::owned::Problem;
    use model::binary::linear::owned::Model;
    use solver::linear::Action as SolverAction;
    use solver::linear::perceptron::step::{Input as StepInput, Output as StepOutput};
    use solver::linear::{Trait as SolverTrait, Error as SolverError};

    type TestExample = Example<f64>;
    type TestWeights = Example<f64>;

    struct DummyStep(f64);

    impl<P, M> StepTrait<P, M> for DummyStep
        where P: BinaryProblemTrait<Example = M::Example>,
              M: BinaryLinearModelTrait,
              P::Example: LinearExampleTrait
{
        fn eval(&mut self, input: StepInput<P, M>) -> StepOutput<P, M> {
            self.0 *= 0.75;
            StepOutput {
                error: self.0,
                epoch: input.epoch,
                problem: input.problem,
                model: input.model,
                delta: input.delta,
            }
        }
    }

    #[test]
    fn solve() {
        let positive_set = ExampleSet::new(vec![
            dense_vec![1.0, 1.0],
        ]);
        let negative_set = ExampleSet::new(vec![
            dense_vec![0.0, 0.0],
            dense_vec![0.0, 1.0],
            dense_vec![1.0, 0.0],
        ]);
        let problem = Problem::new(positive_set, negative_set);
        let step = DummyStep(1.0);
        let mut solver = Solver::new(step);
        let max_epochs = 10;
        let result: Result<Model<Example<f64>>, SolverError> =
            solver.solve(problem, max_epochs, |state| {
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
