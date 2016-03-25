pub mod perceptron;

use example::linear::Trait as LinearExampleTrait;
use problem::binary::Trait as BinaryProblemTrait;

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

#[derive(PartialEq, Debug)]
pub struct Input<'a, P> where P: 'a {
    pub max_epochs: usize,
    pub problem: &'a P,
}

#[derive(PartialEq, Debug)]
pub struct Output<W> {
    pub epochs: usize,
    pub bias: f64,
    pub weights: W,
}

pub trait Trait<P>
where P: BinaryProblemTrait,
      P::Example: LinearExampleTrait {
    type State;
    fn solve<F>(&mut self, input: Input<P>, mut callback: F) -> Result<Output<<P::Example as LinearExampleTrait>::Weights>, Error>
        where F: FnMut(usize, &Self::State) -> Action;
}
