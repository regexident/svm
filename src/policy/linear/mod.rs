//! Policies used to influence linear optimization updates.

pub mod simple;

use example::linear::Trait as ExampleTrait;
use model::binary::linear::Trait as ModelTrait;

use gradient::linear::Gradient;
use policy::Action;

/// A trait for linear optimization policies.
pub trait Trait<M>
    where M: ModelTrait,
          M::Example: ExampleTrait
{
    fn eval(&mut self,
            model: &M,
            gradient: Option<Gradient<M::Example>>)
            -> Action<Option<Gradient<M::Example>>>;
}

/// Due to a [bug in the type inference](https://github.com/rust-lang/rust/issues/24735) one may
/// need to explicitly specify all input parameter types when passing a closure as policy to Trait:
impl<M, F> Trait<M> for F
    where M: ModelTrait,
          M::Example: ExampleTrait,
          F: FnMut(&M, Option<Gradient<M::Example>>) -> Action<Option<Gradient<M::Example>>>
{
    fn eval(&mut self,
            model: &M,
            gradient: Option<Gradient<M::Example>>)
            -> Action<Option<Gradient<M::Example>>> {
        self(model, gradient)
    }
}
