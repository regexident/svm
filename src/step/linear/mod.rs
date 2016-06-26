pub mod perceptron;

use example::linear::Trait as ExampleTrait;
use model::binary::Trait as ModelTrait;
use model::binary::linear::Trait as LinearModelTrait;
use problem::binary::Trait as ProblemTrait;

use gradient::linear::Gradient;

pub trait Trait<P>
    where P: ProblemTrait,
          P::Example: ExampleTrait
{
    fn eval<M>(&mut self, problem: &P, model: &M) -> (f64, Gradient<M>)
        where M: ModelTrait<P::Example> + LinearModelTrait<Example = P::Example>;
}
