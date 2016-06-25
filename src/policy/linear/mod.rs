use example::linear::Trait as LinearExampleTrait;
use model::binary::linear::owned::Model;
use gradient::linear::Gradient;
use policy::Action;

/// Due to a [bug in the type inference](https://github.com/rust-lang/rust/issues/24735) one may
/// need to explicitly specify all input parameter types when passing a closure as policy to Trait:
pub trait Trait<E>
    : FnMut(&Model<E>, Gradient<E::Weights>, f64) -> Action<Gradient<E::Weights>>
    where E: LinearExampleTrait
{
}

impl<E, F> Trait<E> for F
    where E: LinearExampleTrait,
          F: FnMut(&Model<E>, Gradient<E::Weights>, f64) -> Action<Gradient<E::Weights>>
{
}
