pub mod perceptron;

use example::linear::Trait as ExampleTrait;
use model::binary::linear::optimizable::Trait as ModelTrait;

use error::linear::Error;
use gradient::linear::Gradient;
use heuristic::linear::Choices;

pub trait Trait<M>
    where M: ModelTrait,
          M::Example: ExampleTrait
{
    fn eval(&mut self,
            model: &M,
            choices: Choices<M::Identifier>)
            -> Result<(f64, Gradient<M::Example>), Error>;
}
