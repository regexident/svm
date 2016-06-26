pub mod perceptron;

use example::linear::Trait as LinearExampleTrait;
use problem::binary::Trait as BinaryProblemTrait;
use policy::linear::Trait as LinearPolicyTrait;

use model::binary::linear::owned::Model as OwnedModel;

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
    fn solve<F>(&mut self, input: Input<P>, policy: F) -> Result<OwnedModel<P::Example>, Error>
        where F: LinearPolicyTrait<OwnedModel<P::Example>>;
}
