use std::result;

use label::Label as LabelTrait;
use example::Example as ExampleTrait;
pub use example::vector::Linear as LinearExampleTrait;
use model::binary::Model as BinaryModelTrait;

pub type Result<M> = result::Result<M, Error>;

#[derive(Debug)]
pub enum Error {
    OverlappingLabels,
    Unknown,
}

pub struct Model<L, E>
where L: LabelTrait, E: LinearExampleTrait {
    labels: (L, L),
    bias: f64,
    weights: <E as LinearExampleTrait>::Weights,
}

impl<L, E, W> Model<L, E>
where L: LabelTrait, E: LinearExampleTrait<Weights=W> {
    fn new(labels: (L, L), bias: f64, weights: W) -> Result<Self> {
        if labels.0 == labels.1 {
            return Err(Error::OverlappingLabels)
        }
        Ok(Model {
            labels: labels,
            bias: bias,
            weights: weights,
        })
    }
}

impl<L, E> BinaryModelTrait for Model<L, E>
where L: LabelTrait, E: LinearExampleTrait {
    type Label = L;
    type Example = E;

    fn labels(&self) -> (&L, &L) {
        (&self.labels.0, &self.labels.1)
    }

    fn margin(&self, example: &E) -> f64 {
        self.bias + example.margin(&self.weights)
    }
}
