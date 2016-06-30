use std::fmt;

use example::linear::Trait as ExampleTrait;
use model::binary::linear::Trait as ModelTrait;

pub struct Gradient<M>
    where M: ModelTrait
{
    pub bias: f64,
    pub weights: <M::Example as ExampleTrait>::Weights,
}

impl<M> Gradient<M>
    where M: ModelTrait
{
    #[inline]
    pub fn new_with(bias: f64, weights: <M::Example as ExampleTrait>::Weights) -> Self {
        Gradient {
            bias: bias,
            weights: weights,
        }
    }
}

impl<M> Default for Gradient<M>
    where M: ModelTrait
{
    #[inline]
    fn default() -> Self {
        Gradient {
            bias: 0.0,
            weights: <M::Example as ExampleTrait>::Weights::default(),
        }
    }
}

impl<M> PartialEq<Gradient<M>> for Gradient<M>
    where M: ModelTrait,
          <M::Example as ExampleTrait>::Weights: PartialEq
{
    #[inline]
    fn eq(&self, other: &Gradient<M>) -> bool {
        self.bias.eq(&other.bias) && self.weights.eq(&other.weights)
    }
}

impl<M> fmt::Debug for Gradient<M>
    where M: ModelTrait,
          <M::Example as ExampleTrait>::Weights: fmt::Debug
{
    fn fmt(&self, f: &mut ::std::fmt::Formatter) -> ::std::fmt::Result {
        let _ = write!(f, "{{ ");
        let _ = write!(f, "bias: {}, ", self.bias);
        let _ = write!(f, "weights: {:?}", self.weights);
        let _ = write!(f, " }}");
        Ok(())
    }
}
