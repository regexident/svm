use example::vector::linear::Trait as LinearExampleTrait;
use model::binary::Trait as BinaryModelTrait;
use example::vector::linear::weights::Trait as WeightsTrait;

pub trait Trait: BinaryModelTrait
where Self::Example: LinearExampleTrait {
    type Weights: WeightsTrait<Self::Example>;
    fn new(bias: f64, weights: Self::Weights) -> Self;
}

pub struct Model<E>
where E: LinearExampleTrait {
    bias: f64,
    weights: <E as LinearExampleTrait>::Weights,
}

impl<E> BinaryModelTrait for Model<E>
where E: LinearExampleTrait {
    type Example = E;

    fn margin(&self, example: &E) -> f64 {
        self.bias + self.weights.margin(example)
    }
}

impl<E, W> Trait for Model<E>
where E: LinearExampleTrait<Weights=W>, W: WeightsTrait<E> {
    type Weights = W;

    fn new(bias: f64, weights: W) -> Self {
        Model {
            bias: bias,
            weights: weights,
        }
    }
}
