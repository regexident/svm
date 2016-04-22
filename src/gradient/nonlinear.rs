use std::fmt;
use std::collections::HashMap;

pub use problem::binary::Trait as BinaryProblemTrait;

pub struct Gradient<P>
    where P: BinaryProblemTrait
{
    pub bias: f64,
    pub supports: HashMap<P::Identifier, f64>,
}

impl<P> Gradient<P>
    where P: BinaryProblemTrait
{
    #[inline]
    pub fn new() -> Self {
        Gradient {
            bias: 0.0,
            supports: HashMap::new(),
        }
    }

    #[inline]
    pub fn new_with(bias: f64, supports: HashMap<P::Identifier, f64>) -> Self {
        Gradient {
            bias: bias,
            supports: supports,
        }
    }
}

impl<P> PartialEq<Gradient<P>> for Gradient<P>
    where P: BinaryProblemTrait
{
    fn eq(&self, other: &Gradient<P>) -> bool {
        self.bias.eq(&other.bias) && self.supports.eq(&other.supports)
    }
}

impl<P> fmt::Debug for Gradient<P>
    where P: BinaryProblemTrait,
          P::Identifier: fmt::Debug
{
    fn fmt(&self, f: &mut ::std::fmt::Formatter) -> ::std::fmt::Result {
        let _ = write!(f, "{{ ");
        let _ = write!(f, "bias: {}, ", self.bias);
        let _ = write!(f, "supports: {:?}", self.supports);
        let _ = write!(f, " }}");
        Ok(())
    }
}
