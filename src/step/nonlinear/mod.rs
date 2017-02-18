//! Steps used for step-wise non-linear model optimization.

pub mod smo;

use example::nonlinear::Trait as ExampleTrait;
use model::binary::nonlinear::optimizable::Trait as ModelTrait;

use gradient::nonlinear::Gradient;
use heuristic::nonlinear::Sample;
use optimizer::nonlinear::Parameters;

/// A trait for non-linear optimization steps.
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
