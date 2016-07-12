use example::nonlinear::Trait as ExampleTrait;
use model::binary::nonlinear::optimizable::Trait as ModelTrait;

use gradient::nonlinear::Gradient;
use policy::Action;

pub trait Trait<M>
    : FnMut(&M, Gradient<M::Identifier>, f64) -> Action<Gradient<M::Identifier>>
    where M: ModelTrait,
          M::Example: ExampleTrait
{
    fn eval(&mut self,
            model: &M,
            gradient: Gradient<M::Identifier>,
            error: f64)
            -> Action<Gradient<M::Identifier>>;
}

/// Due to a [bug in the type inference](https://github.com/rust-lang/rust/issues/24735) one may
/// need to explicitly specify all input parameter types when passing a closure as policy to Trait:
impl<M, F> Trait<M> for F
    where M: ModelTrait,
          M::Example: ExampleTrait,
          F: FnMut(&M, Gradient<M::Identifier>, f64) -> Action<Gradient<M::Identifier>>
{
    fn eval(&mut self,
            model: &M,
            gradient: Gradient<M::Identifier>,
            error: f64)
            -> Action<Gradient<M::Identifier>> {
        self(model, gradient, error)
    }
}
