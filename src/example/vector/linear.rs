use example::vector::Trait as VectorExampleTrait;

pub trait Trait: VectorExampleTrait {
    type Weights: self::weights::Trait<Self>;
}

pub trait AddScaled<RHS, S> {
    type Output;
    fn add_scaled(self, rhs: &RHS, scale: S) -> Self::Output;
}

pub mod weights {
    pub trait Trait<E>: Clone
    where E: super::Trait {
        fn new() -> Self;
        fn update(self, factor: f64, example: &E) -> Self where E: super::Trait;
        fn margin(&self, rhs: &E) -> f64 where E: super::Trait;
    }
}
