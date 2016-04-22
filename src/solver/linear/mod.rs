pub mod perceptron;

pub use example::linear::Trait as LinearExampleTrait;
pub use problem::binary::Trait as BinaryProblemTrait;

use model::binary::linear::owned::Model;
use gradient::linear::Gradient;

#[derive(Clone, PartialEq, Debug)]
pub enum Action<S> {
    Continue(S),
    Stop,
}

#[derive(PartialEq, Debug)]
pub enum Error {
    NotEnoughExamples,
}

#[derive(PartialEq, Debug)]
pub struct Input<'a, P>
    where P: 'a
{
    pub max_epochs: usize,
    pub problem: &'a P,
}

pub trait Trait<P>
    where P: BinaryProblemTrait,
          P::Example: LinearExampleTrait
{
    fn solve<F>(&mut self, input: Input<P>, policy: F) -> Result<Model<P::Example>, Error>
        where F: FnMut(&Model<P::Example>, Gradient<P::Example>, f64) -> Action<Gradient<P::Example>>;
}
