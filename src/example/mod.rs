/// A trait for training examples used in classification training.
pub trait Trait: Clone {}

/// Examples for linear classification training.
pub mod linear {
    use example::Trait as ExampleTrait;
    use weights::Trait as WeightsTrait;

    /// A trait for training examples used in linear classification training.
    pub trait Trait: ExampleTrait + Default {
        /// Weights used by linear classification models.
        type Weights: WeightsTrait<Self>;
    }
}

/// Examples for non-linear classification training.
pub mod nonlinear {
    use example::Trait as ExampleTrait;

    /// A trait for training examples used in non-linear classification training.
    pub trait Trait: ExampleTrait {}
}
