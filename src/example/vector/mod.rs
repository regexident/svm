#[macro_use]
pub mod dense;

#[macro_use]
pub mod sparse;

pub use std::ops::AddAssign;

pub use example::Trait as ExampleTrait;

pub trait AddScaled<RHS, S> {
    type Output;
    fn add_scaled(self, rhs: &RHS, scale: S) -> Self::Output;
}

pub trait Dot<RHS = Self> {
    fn dot(&self, rhs: &RHS) -> f64;
}

pub trait Trait: ExampleTrait + Default + AddScaled<Self, f64> + Dot<Self> {}
