use std::fmt;

use example::linear::Trait as LinearExampleTrait;
use weights::Trait as LinearExampleWeightsTrait;
use model::binary::Trait as BinaryModelTrait;
use model::binary::linear::Trait as BinaryLinearModelTrait;

pub struct Model<E>
    where E: LinearExampleTrait
{
    bias: f64,
    weights: E::Weights,
}

impl<E, W> BinaryLinearModelTrait for Model<E>
    where E: LinearExampleTrait<Weights = W>,
          W: LinearExampleWeightsTrait<E>
{
    type Example = E;
    type Weights = W;

    #[inline]
    fn new() -> Self {
        let bias = 0.0;
        let weights = W::default();
        Model::new_with(bias, weights)
    }

    #[inline]
    fn new_with(bias: f64, weights: W) -> Self {
        Model {
            bias: bias,
            weights: weights,
        }
    }

    #[inline]
    fn update(mut self, bias: f64, weights: Self::Weights) -> Self {
        self.bias = bias;
        self.weights = weights;
        self
    }

    #[inline]
    fn bias(&self) -> f64 {
        self.bias
    }

    #[inline]
    fn weights(&self) -> &Self::Weights {
        &self.weights
    }
}

impl<E> BinaryModelTrait<E> for Model<E>
    where E: LinearExampleTrait
{
    #[inline]
    fn margin(&self, example: &E) -> f64 {
        self.bias + self.weights.margin(example)
    }
}

impl<E> fmt::Debug for Model<E>
    where E: LinearExampleTrait + fmt::Debug,
          E::Weights: fmt::Debug
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let _ = write!(f, "{{ ");
        let _ = write!(f, "bias: {}, ", self.bias);
        let _ = write!(f, "weights: {:?}", self.weights);
        let _ = write!(f, " }}");
        Ok(())
    }
}
