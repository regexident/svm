pub mod smo;

use example::nonlinear::Trait as ExampleTrait;
use model::binary::nonlinear::optimizable::Trait as ModelTrait;
use policy::nonlinear::Trait as PolicyTrait;

pub struct Parameters {
    pub c: f64,
    pub tolerance: f64,
}

pub trait Trait<M>
    where M: ModelTrait,
          M::Example: ExampleTrait
{
    fn optimize<F>(&mut self, model: M, policy: F) -> M where F: PolicyTrait<M>;
}
