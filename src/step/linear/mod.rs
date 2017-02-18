//! Steps used for step-wise linear model optimization.

pub mod perceptron;

use example::linear::Trait as ExampleTrait;
use model::binary::linear::optimizable::Trait as ModelTrait;

use gradient::linear::Gradient;
use heuristic::linear::Sample;
use optimizer::linear::Parameters;

/// A trait for linear optimization steps.
pub trait Trait<M>
    where M: ModelTrait,
          M::Example: ExampleTrait
{
    fn eval(&mut self,
            model: &M,
            samples: Vec<Sample<M::Identifier>>,
            parameters: &Parameters)
            -> Option<Gradient<M::Example>>;
}
