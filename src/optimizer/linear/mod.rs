pub mod perceptron;

use example::linear::Trait as ExampleTrait;
use model::binary::linear::optimizable::Trait as ModelTrait;

pub struct Parameters {
    pub batch_size: usize,
    pub c: f64,
    pub tolerance: f64,
}

pub trait Trait<M>
    where M: ModelTrait,
          M::Example: ExampleTrait
{
    fn optimize(&mut self, model: M, parameters: Parameters) -> M;
}
