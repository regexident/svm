pub trait Trait: Clone {}

pub mod linear {
    use example::Trait as ExampleTrait;
    use weights::Trait as WeightsTrait;

    pub trait Trait: ExampleTrait + Default {
        type Weights: WeightsTrait<Self>;
    }
}

pub mod nonlinear {
    use example::Trait as ExampleTrait;

    pub trait Trait: ExampleTrait {}
}
