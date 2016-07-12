pub mod perceptron;

use error::linear::Error;
use example::linear::Trait as ExampleTrait;
use heuristic::linear::Trait as HeuristicTrait;
use model::binary::linear::optimizable::Trait as ModelTrait;
use policy::linear::Trait as PolicyTrait;

pub trait Trait<M>
    where M: ModelTrait,
          M::Example: ExampleTrait
{
    fn optimize<F>(&mut self, model: M, policy: F) -> Result<M, Error> where F: PolicyTrait<M>;
}
