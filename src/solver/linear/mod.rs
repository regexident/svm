pub mod perceptron;

use example::linear::Trait as ExampleTrait;
use problem::binary::Trait as ProblemTrait;
use model::binary::Trait as ModelTrait;
use model::binary::linear::Trait as LinearModelTrait;
use policy::linear::Trait as PolicyTrait;

#[derive(PartialEq, Debug)]
pub enum Error {}

pub trait Trait<P, M>
    where P: ProblemTrait,
          P::Example: ExampleTrait,
          M: ModelTrait<P::Example>,
          M: LinearModelTrait<Example = P::Example>
{
    fn solve<F>(&mut self, problem: &P, policy: F) -> Result<M, Error> where F: PolicyTrait<M>;
}
