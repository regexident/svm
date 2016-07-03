pub mod constant;

use example::linear::Trait as ExampleTrait;
use model::binary::linear::Trait as ModelTrait;
use gradient::linear::Gradient;
use policy::Action;

/// Due to a [bug in the type inference](https://github.com/rust-lang/rust/issues/24735) one may
/// need to explicitly specify all input parameter types when passing a closure as policy to Trait:
pub trait Trait<M>
    where M: ModelTrait,
          M::Example: ExampleTrait
{
    fn eval(&mut self, model: &M, gradient: Gradient<M>, error: f64) -> Action<Gradient<M>>;
}

impl<M, F> Trait<M> for F
    where M: ModelTrait,
          M::Example: ExampleTrait,
          F: FnMut(&M, Gradient<M>, f64) -> Action<Gradient<M>>
{
    fn eval(&mut self, model: &M, gradient: Gradient<M>, error: f64) -> Action<Gradient<M>> {
        self(model, gradient, error)
    }
}
