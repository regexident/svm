use model::binary::nonlinear::Trait as ModelTrait;
use gradient::nonlinear::Gradient;
use policy::Action;

/// Due to a [bug in the type inference](https://github.com/rust-lang/rust/issues/24735) one may
/// need to explicitly specify all input parameter types when passing a closure as policy to Trait:
pub trait Trait<M>
    : FnMut(&M, Gradient<M>, f64) -> Action<Gradient<M>>
    where M: ModelTrait
{
}

impl<M, F> Trait<M> for F
    where M: ModelTrait,
          F: FnMut(&M, Gradient<M>, f64) -> Action<Gradient<M>>
{
}
