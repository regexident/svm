pub mod dense;
pub mod sparse;

pub trait Trait {
    type Values;
    fn values(self) -> Self::Values;
}

pub trait AddScaled<RHS, S> {
    type Output;
    fn add_scaled(self, rhs: RHS, scale: S) -> Self::Output;
}

pub trait Zip<RHS = Self> {
    type Item;
    type Output: Iterator<Item=Self::Item>;
    fn zip(self, rhs: RHS) -> Self::Output;
}

pub trait Dot<RHS = Self> {
    type Output;
    fn dot(self, rhs: RHS) -> Self::Output;
}
