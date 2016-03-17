pub mod perceptron;

use example::linear::Trait as LinearExampleTrait;
use problem::binary::Trait as BinaryProblemTrait;
use model::binary::linear::Trait as BinaryLinearModelTrait;

#[derive(Clone, PartialEq, Debug)]
pub enum Action {
    Continue {
        eta: f64,
        momentum: f64,
    },
    Stop,
}

#[derive(PartialEq, Debug)]
pub enum Error {
    NotEnoughExamples,
}

pub struct Input<P> {
    pub epochs: usize,
    pub problem: P,
}

pub struct Output<M> {
    pub epochs: usize,
    pub model: M,
}

pub trait Trait<P, M>
where P: BinaryProblemTrait<Example=M::Example>,
      M::Example: LinearExampleTrait,
      M: BinaryLinearModelTrait {
    type State;
    fn solve<F>(&mut self, input: Input<P>, mut callback: F) -> Result<Output<M>, Error>
        where F: FnMut(&Self::State) -> Action;
}
