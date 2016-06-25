use std::fmt;

pub struct Gradient<W> {
    pub bias: f64,
    pub weights: W,
}

impl<W> Gradient<W>
    where W: Default
{
    #[inline]
    pub fn new_with(bias: f64, weights: W) -> Self {
        Gradient {
            bias: bias,
            weights: weights,
        }
    }
}

impl<W> Default for Gradient<W>
    where W: Default
{
    #[inline]
    fn default() -> Self {
        Gradient {
            bias: 0.0,
            weights: W::default(),
        }
    }
}

impl<W> PartialEq<Gradient<W>> for Gradient<W>
    where W: PartialEq
{
    fn eq(&self, other: &Gradient<W>) -> bool {
        self.bias.eq(&other.bias) && self.weights.eq(&other.weights)
    }
}

impl<W> fmt::Debug for Gradient<W>
    where W: fmt::Debug
{
    fn fmt(&self, f: &mut ::std::fmt::Formatter) -> ::std::fmt::Result {
        let _ = write!(f, "{{ ");
        let _ = write!(f, "bias: {}, ", self.bias);
        let _ = write!(f, "weights: {:?}", self.weights);
        let _ = write!(f, " }}");
        Ok(())
    }
}
