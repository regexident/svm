pub use example::linear::Trait as LinearExampleTrait;

// use model::binary::linear::owned::Model;
// use gradient::linear::Gradient;

#[derive(Clone, PartialEq, Debug)]
pub enum Action<S> {
    Continue(S),
    Stop,
}

// pub trait Trait<E: LinearExampleTrait>: for<'a> FnMut(&'a Model<E>, Gradient<E>, f64) -> Action<Gradient<E>> {}
// impl<T, E> Trait<E> for T where for<'a>T: FnMut(&'a Model<E>, Gradient<E>, f64) -> Action<Gradient<E>>, E: LinearExampleTrait {}
