use std::fmt;

use problem::binary::Trait as ProblemTrait;
use example::linear::Trait as ExampleTrait;
use weights::Trait as WeightsTrait;
use model::binary::Trait as ModelTrait;
use model::binary::linear::Trait as LinearModelTrait;
use gradient::linear::Gradient;

#[derive(Default)]
pub struct Model<E>
    where E: ExampleTrait
{
    bias: f64,
    weights: E::Weights,
}

impl<E> LinearModelTrait for Model<E>
    where E: ExampleTrait
{
    type Example = E;

    #[inline]
    fn default_with<P>(_problem: &P) -> Self
        where P: ProblemTrait<Example = Self::Example>
    {
        Model {
            bias: 0.0,
            weights: <P::Example as ExampleTrait>::Weights::default(),
        }
    }

    #[inline]
    fn new_with(bias: f64, weights: E::Weights) -> Self {
        Model {
            bias: bias,
            weights: weights,
        }
    }

    #[inline]
    fn update(mut self, gradient: Gradient<Self>) -> Self {
        let Gradient { bias, weights } = gradient;
        self.bias += bias;
        self.weights = self.weights.apply_gradient(&weights);
        self
    }

    #[inline]
    fn bias(&self) -> f64 {
        self.bias
    }

    #[inline]
    fn weights(&self) -> &E::Weights {
        &self.weights
    }
}

impl<E> ModelTrait<E> for Model<E>
    where E: ExampleTrait
{
    #[inline]
    fn margin(&self, example: &E) -> f64 {
        self.bias + self.weights.dot_product(example)
    }
}

impl<E> fmt::Debug for Model<E>
    where E: ExampleTrait + fmt::Debug,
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
