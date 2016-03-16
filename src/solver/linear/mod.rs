pub mod perceptron;

use std::result;

use example::vector::linear::Trait as LinearExampleTrait;
use problem::binary::Trait as BinaryProblemTrait;
use solver::linear::perceptron::step::Output as StepOutput;
use model::binary::linear::Trait as BinaryModelTrait;

#[derive(Clone, PartialEq, Debug)]
pub enum Action {
    Continue { eta: f64, momentum: f64 },
    Stop,
}

#[derive(PartialEq, Debug)]
pub enum Error {
    NotEnoughExamples,
}

pub type Result<M> = result::Result<M, Error>;

pub trait Trait {
    fn solve<P, E, F, M>(&mut self,
                      problem: P,
                      iterations: usize,
                      mut callback: F)
                      -> Result<M>
        where P: BinaryProblemTrait<Example = E>,
              E: LinearExampleTrait,
              F: FnMut(&StepOutput<P, M>) -> Action,
              M: BinaryModelTrait<Example=E, Weights=<E as LinearExampleTrait>::Weights>;
}
