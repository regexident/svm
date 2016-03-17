use example::Trait as ExampleTrait;

pub trait Trait: ExampleTrait {
    type Weights: self::weights::Trait<Self>;
}

pub mod weights {
    pub trait Trait<E>: Clone
    where E: super::Trait {
        fn new() -> Self;
        fn apply_example(self, example: &E, factor: f64) -> Self where E: super::Trait;
        fn apply_gradient(self, gradient: &Self, factor: f64) -> Self;
        fn margin(&self, rhs: &E) -> f64 where E: super::Trait;
        fn squared_magnitude(&self) -> f64;
    }
}
