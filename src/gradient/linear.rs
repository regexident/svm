use std::fmt;

pub use example::linear::Trait as LinearExampleTrait;
pub use example::linear::weights::Trait as LinearExampleWeightsTrait;

pub struct Gradient<E>
    where E: LinearExampleTrait
{
    pub bias: f64,
    pub weights: E::Weights,
}

impl<E> Gradient<E>
    where E: LinearExampleTrait
{
    #[inline]
    pub fn new() -> Self {
        Gradient {
            bias: 0.0,
            weights: E::Weights::new(),
        }
    }

    #[inline]
    pub fn new_with(bias: f64, weights: E::Weights) -> Self {
        Gradient {
            bias: bias,
            weights: weights,
        }
    }
}

impl<E> PartialEq<Gradient<E>> for Gradient<E>
    where E: LinearExampleTrait,
          E::Weights: PartialEq
{
    fn eq(&self, other: &Gradient<E>) -> bool {
        self.bias.eq(&other.bias) && self.weights.eq(&other.weights)
    }
}

impl<E> fmt::Debug for Gradient<E>
    where E: LinearExampleTrait,
          E::Weights: fmt::Debug
{
    fn fmt(&self, f: &mut ::std::fmt::Formatter) -> ::std::fmt::Result {
        let _ = write!(f, "{{ ");
        let _ = write!(f, "bias: {}, ", self.bias);
        let _ = write!(f, "weights: {:?}", self.weights);
        let _ = write!(f, " }}");
        Ok(())
    }
}
