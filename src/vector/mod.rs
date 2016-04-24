#[macro_use]
pub mod dense;

#[macro_use]
pub mod sparse;

pub use std::ops::AddAssign;

pub use example::Trait as ExampleTrait;

pub trait AddScaled<Rhs = Self, S = f64> {
    type Output;
    fn add_scaled(self, rhs: Rhs, scale: S) -> Self::Output;
}

pub trait AddAssignScaled<Rhs = Self, S = f64> {
    fn add_assign_scaled(&mut self, rhs: Rhs, scale: S);
}

pub trait Dot<Rhs = Self> {
    fn dot(&self, rhs: Rhs) -> f64;
}

pub trait Trait: ExampleTrait + Default + for<'b> Dot<&'b Self> + for<'b> AddScaled<&'b Self, f64> {}
