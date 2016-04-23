use std::fmt;
// pub use std::ops::{Add, AddAssign, Sub, SubAssign, Mul, MulAssign, Div, DivAssign};
// pub use std::iter::{IntoIterator, FromIterator, Enumerate};
// pub use std::num::Zero;

pub use example::Trait as ExampleTrait;
pub use weights::Trait as LinearExampleWeightsTrait;
pub use example::vector::Trait as VectorExampleTrait;
// pub use example::vector::{Dot, AddScaled};

pub trait Trait<E>: Clone
    where E: ExampleTrait
{
    fn new() -> Self;
    fn apply_example(self, example: &E, factor: f64) -> Self;
    fn apply_gradient(self, gradient: &Self) -> Self;
    fn margin(&self, rhs: &E) -> f64;
    fn squared_magnitude(&self) -> f64;
}

#[derive(Clone)]
pub struct Weights<E>
    where E: VectorExampleTrait
{
    inner: (E, E)
}

impl<E> LinearExampleWeightsTrait<E> for Weights<E>
    where E: VectorExampleTrait + Clone
{
    #[inline]
    fn new() -> Self {
        Weights {
            inner: (E::default(), E::default())
        }
    }

    #[inline]
    fn apply_example(mut self, example: &E, factor: f64) -> Self {
        // self.inner.0 = self.inner.0.add_scaled(example, factor);
        self
    }

    #[inline]
    fn apply_gradient(mut self, gradient: &Self) -> Self {
        // self.inner.0 = self.inner.0 + gradient.inner.0; // FIXME! AddAssign
        self
    }

    #[inline]
    fn margin(&self, rhs: &E) -> f64 {
        self.inner.0.dot(rhs)
    }

    #[inline]
    fn squared_magnitude(&self) -> f64 {
        self.inner.0.dot(&self.inner.0)
    }
}
