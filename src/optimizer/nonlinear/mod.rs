pub mod smo;

use example::nonlinear::Trait as ExampleTrait;
use model::binary::nonlinear::optimizable::Trait as ModelTrait;

pub struct Parameters {
    pub c: f64,
    pub tolerance: f64,
}

pub trait Trait<M>
    where M: ModelTrait,
          M::Example: ExampleTrait
{
    fn optimize(&mut self, model: M, parameters: Parameters) -> M;
}
