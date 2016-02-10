use example::vector::Trait as VectorExampleTrait;

pub trait Trait: VectorExampleTrait {
    type Weights: self::weights::Trait<Self>;
    fn dimensionality(&self) -> usize;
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

pub mod weights {
    pub trait Trait<E>: super::AddScaled<E, f64>
    where E: super::Trait {
        fn new(dimensionality: usize) -> Self;
        fn update(&mut self, factor: f64, example: &E)
        where E: super::Trait;
        fn margin(&self, rhs: &E) -> f64
        where E: super::Trait;
    }
}
