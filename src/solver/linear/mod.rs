pub mod perceptron;

use example::linear::Trait as ExampleTrait;
use problem::binary::Trait as ProblemTrait;
use model::binary::Trait as ModelTrait;
use model::binary::linear::Trait as LinearModelTrait;
use policy::linear::Trait as PolicyTrait;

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
    where P: ProblemTrait,
          P::Example: ExampleTrait
{
    fn solve<F, M>(&mut self, input: Input<P>, policy: F) -> Result<M, Error>
        where F: PolicyTrait<M>,
              M: ModelTrait<P::Example> + LinearModelTrait<Example = P::Example>;
}
