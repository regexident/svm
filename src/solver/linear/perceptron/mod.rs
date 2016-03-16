pub mod step;

use std::f64;

use example::vector::linear::Trait as LinearExampleTrait;
use example::vector::linear::weights::Trait as LinearExampleWeightsTrait;
use problem::binary::Trait as BinaryProblemTrait;
use solver::linear::perceptron::step::{Input as StepInput, Delta as StepDelta, Output as StepOutput};
use solver::linear::perceptron::step::Trait as StepTrait;
use model::binary::linear::Trait as BinaryModelTrait;
use solver::linear::{Action, Result, Trait};

pub struct Solver<S> {
    step: S,
}

impl<S> Solver<S> where S: StepTrait {
    pub fn new(step: S) -> Solver<S> {
        Solver { step: step }
    }
}

impl<S> Trait for Solver<S> where S: StepTrait {
    fn solve<P, E, F, M>(&mut self,
                      problem: P,
                      iterations: usize,
                      mut callback: F)
                      -> Result<M>
        where P: BinaryProblemTrait<Example = E>,
              E: LinearExampleTrait,
              F: FnMut(&StepOutput<P, M>) -> Action,
              M: BinaryModelTrait<Example=E, Weights=<E as LinearExampleTrait>::Weights>
    {
        let initial_model = M::new(0.0, <E::Weights as LinearExampleWeightsTrait<E>>::new());
        let initial_delta = StepDelta {
            bias: 0.0,
            weights: <M::Weights as LinearExampleWeightsTrait<M::Example>>::new()
        };
        let mut output = StepOutput {
            error: f64::INFINITY,
            epoch: 0,
            problem: &problem,
            model: initial_model,
            delta: initial_delta,
        };
        for iteration in 1..(iterations + 1) {
            let action = callback(&output);
            match action {
                Action::Continue { eta, momentum } => {
                    output = self.step.eval(StepInput {
                        eta: eta,
                        momentum: momentum,
                        epoch: iteration,
                        problem: &problem,
                        model: output.model,
                        delta: output.delta,
                    });
                },
                Action::Stop => {
                    break;
                }
            }
        }
        Ok(output.model)
    }
}

#[cfg(test)]
mod test {
    use expectest::prelude::*;

    use super::*;

    use std::iter::FromIterator;

    use solver::linear::perceptron::step::Trait as StepTrait;
    use example::vector::linear::Trait as LinearExampleTrait;
    use example::vector::linear::weights::Trait as LinearExampleWeightsTrait;
    use problem::binary::Trait as BinaryProblemTrait;
    use model::binary::linear::Trait as BinaryLinearModelTrait;

    use example::vector::dense::Example;
    use example_set::owned::ExampleSet;
    use problem::binary::owned::Problem;
    use model::binary::linear::owned::Model;
    use solver::linear::Action as SolverAction;
    use solver::linear::perceptron::step::{Input as StepInput, Output as StepOutput};
    use solver::linear::{Trait as SolverTrait, Result as SolverResult};

    type TestExample = Example<f64>;
    type TestWeights = Example<f64>;

    struct DummyStep(f64);

    impl StepTrait for DummyStep {
        fn eval<'a, P, M>(&mut self, input: StepInput<'a, P, M>) -> StepOutput<'a, P, M>
        where P: BinaryProblemTrait<Example=M::Example>,
              M: BinaryLinearModelTrait,
              P::Example: LinearExampleTrait {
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
        let result: SolverResult<Model<Example<f64>>> = solver.solve(problem, max_epochs, |state| {
            let c: f64 = (state.epoch as u32).into();
            let m: f64 = (max_epochs as u32).into();
            let eta = 1.0 - (c / m);
            let momentum = 0.0;
            SolverAction::Continue {
                eta: eta, momentum: momentum
            }
        });
        expect!(result).to(be_ok());
    }
}
