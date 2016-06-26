pub mod perceptron;

use example::linear::Trait as ExampleTrait;
use model::binary::Trait as ModelTrait;
use model::binary::linear::Trait as LinearModelTrait;
use problem::binary::Trait as ProblemTrait;

use gradient::linear::Gradient;

pub trait Trait<P, M>
    where P: ProblemTrait,
          P::Example: ExampleTrait,
          M: ModelTrait<P::Example> + LinearModelTrait<Example = P::Example>
{
    fn eval(&mut self, problem: &P, model: &M) -> (f64, Gradient<M>);
}
