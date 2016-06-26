use std::fmt;

use model::binary::linear::Trait as BinaryLinearModelTrait;

pub struct Gradient<M>
    where M: BinaryLinearModelTrait
{
    pub bias: f64,
    pub weights: M::Weights,
}

impl<M> Gradient<M>
    where M: BinaryLinearModelTrait
{
    #[inline]
    pub fn new_with(bias: f64, weights: <M as BinaryLinearModelTrait>::Weights) -> Self {
        Gradient {
            bias: bias,
            weights: weights,
        }
    }
}

impl<M> Default for Gradient<M>
    where M: BinaryLinearModelTrait,
          <M as BinaryLinearModelTrait>::Weights: Default
{
    #[inline]
    fn default() -> Self {
        Gradient {
            bias: 0.0,
            weights: <M as BinaryLinearModelTrait>::Weights::default(),
        }
    }
}

impl<M> PartialEq<Gradient<M>> for Gradient<M>
    where M: BinaryLinearModelTrait,
          <M as BinaryLinearModelTrait>::Weights: PartialEq
{
    fn eq(&self, other: &Gradient<M>) -> bool {
        self.bias.eq(&other.bias) && self.weights.eq(&other.weights)
    }
}

impl<M> fmt::Debug for Gradient<M>
    where M: BinaryLinearModelTrait,
          M::Weights: fmt::Debug
{
    fn fmt(&self, f: &mut ::std::fmt::Formatter) -> ::std::fmt::Result {
        let _ = write!(f, "{{ ");
        let _ = write!(f, "bias: {}, ", self.bias);
        let _ = write!(f, "weights: {:?}", self.weights);
        let _ = write!(f, " }}");
        Ok(())
    }
}
