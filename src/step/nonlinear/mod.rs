pub mod smo;

use example::nonlinear::Trait as ExampleTrait;
use model::binary::nonlinear::optimizable::Trait as ModelTrait;

use gradient::nonlinear::Gradient;
use heuristic::nonlinear::Sample;
use optimizer::nonlinear::Parameters;

pub trait Trait<M>
    where M: ModelTrait,
          M::Example: ExampleTrait
{
    fn eval(&mut self,
            model: &M,
            samples: (Sample<M::Identifier>, Sample<M::Identifier>),
            parameters: &Parameters)
            -> Option<Gradient<M::Identifier>>;
}
