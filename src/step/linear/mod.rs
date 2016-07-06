pub mod perceptron;

use example::linear::Trait as ExampleTrait;
use model::binary::linear::optimizable::Trait as LinearModelTrait;

use gradient::linear::Gradient;

pub trait Trait<M>
    where M: LinearModelTrait,
          M::Example: ExampleTrait
{
    fn eval(&mut self, model: &M) -> (f64, Gradient<M::Example>);
}
