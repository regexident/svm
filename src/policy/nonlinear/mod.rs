use model::binary::nonlinear::Trait as ModelTrait;
use gradient::nonlinear::Gradient;
use policy::Action;

/// Due to a [bug in the type inference](https://github.com/rust-lang/rust/issues/24735) one may
/// need to explicitly specify all input parameter types when passing a closure as policy to Trait:
pub trait Trait<'a, M>
    : FnMut(&M, Gradient<'a, M>, f64) -> Action<Gradient<'a, M>>
    where M: 'a + ModelTrait
{
}

impl<'a, M, F> Trait<'a, M> for F
    where M: 'a + ModelTrait,
          F: FnMut(&M, Gradient<'a, M>, f64) -> Action<Gradient<'a, M>>
{
}
