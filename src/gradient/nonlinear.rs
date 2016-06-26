use std::fmt;
use std::collections::HashMap;

use model::binary::nonlinear::Trait as BinaryNonLinearModelTrait;

pub struct Gradient<M>
    where M: BinaryNonLinearModelTrait
{
    pub bias: f64,
    pub supports: HashMap<M::Identifier, f64>,
}

impl<M> Gradient<M>
    where M: BinaryNonLinearModelTrait
{
    #[inline]
    pub fn new() -> Self {
        Gradient {
            bias: 0.0,
            supports: HashMap::new(),
        }
    }

    #[inline]
    pub fn new_with(bias: f64, supports: HashMap<M::Identifier, f64>) -> Self {
        Gradient {
            bias: bias,
            supports: supports,
        }
    }
}

impl<M> PartialEq<Gradient<M>> for Gradient<M>
    where M: BinaryNonLinearModelTrait
{
    fn eq(&self, other: &Gradient<M>) -> bool {
        self.bias.eq(&other.bias) && self.supports.eq(&other.supports)
    }
}

impl<M> fmt::Debug for Gradient<M>
    where M: BinaryNonLinearModelTrait,
          M::Identifier: fmt::Debug
{
    fn fmt(&self, f: &mut ::std::fmt::Formatter) -> ::std::fmt::Result {
        let _ = write!(f, "{{ ");
        let _ = write!(f, "bias: {}, ", self.bias);
        let _ = write!(f, "supports: {:?}", self.supports);
        let _ = write!(f, " }}");
        Ok(())
    }
}
