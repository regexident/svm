use std::fmt;
use std::ops::{Mul, MulAssign};

use example::linear::Trait as ExampleTrait;
use model::binary::Trait as ModelTrait;
use model::binary::linear::Trait as LinearModelTrait;

pub struct Gradient<M>
    where M: ModelTrait,
          M::Example: ExampleTrait
{
    pub bias: f64,
    pub weights: <M::Example as ExampleTrait>::Weights,
}

impl<M> Gradient<M>
    where M: LinearModelTrait,
          M::Example: ExampleTrait
{
    #[inline]
    pub fn new(bias: f64, weights: <<M as ModelTrait>::Example as ExampleTrait>::Weights) -> Self {
        Gradient {
            bias: bias,
            weights: weights,
        }
    }
}

impl<M> Default for Gradient<M>
    where M: LinearModelTrait,
          M::Example: ExampleTrait
{
    #[inline]
    fn default() -> Self {
        Gradient {
            bias: 0.0,
            weights: <<M as ModelTrait>::Example as ExampleTrait>::Weights::default(),
        }
    }
}

impl<M> Mul<f64> for Gradient<M>
    where M: LinearModelTrait,
          M::Example: ExampleTrait,
          <<M as ModelTrait>::Example as ExampleTrait>::Weights: MulAssign<f64>
{
    type Output = Self;

    fn mul(mut self, rhs: f64) -> Self::Output {
        self.mul_assign(rhs);
        self
    }
}

impl<M> MulAssign<f64> for Gradient<M>
    where M: LinearModelTrait,
          M::Example: ExampleTrait,
          <<M as ModelTrait>::Example as ExampleTrait>::Weights: MulAssign<f64>
{
    fn mul_assign(&mut self, rhs: f64) {
        self.bias *= rhs;
        self.weights *= rhs;
    }
}

impl<M> PartialEq<Gradient<M>> for Gradient<M>
    where M: LinearModelTrait,
          M::Example: ExampleTrait,
          <<M as ModelTrait>::Example as ExampleTrait>::Weights: PartialEq
{
    #[inline]
    fn eq(&self, other: &Gradient<M>) -> bool {
        self.bias.eq(&other.bias) && self.weights.eq(&other.weights)
    }
}

impl<M> fmt::Debug for Gradient<M>
    where M: LinearModelTrait,
          M::Example: ExampleTrait,
          <<M as ModelTrait>::Example as ExampleTrait>::Weights: fmt::Debug
{
    fn fmt(&self, f: &mut ::std::fmt::Formatter) -> ::std::fmt::Result {
        let _ = write!(f, "{{ ");
        let _ = write!(f, "bias: {}, ", self.bias);
        let _ = write!(f, "weights: {:?}", self.weights);
        let _ = write!(f, " }}");
        Ok(())
    }
}
