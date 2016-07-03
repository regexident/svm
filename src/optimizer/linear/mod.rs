pub mod perceptron;

use example::linear::Trait as ExampleTrait;
use model::binary::Trait as ModelTrait;
use model::binary::linear::optimizable::Trait as LinearModelTrait;
use policy::linear::Trait as PolicyTrait;

#[derive(PartialEq, Debug)]
pub enum Error {}

pub trait Trait<M>
    where M: ModelTrait + LinearModelTrait,
          M::Example: ExampleTrait
{
    fn optimize<F>(&mut self, model: M, policy: F) -> Result<M, Error> where F: PolicyTrait<M>;
}
