use std::fmt;
use std::ops::{Mul, MulAssign};

use identifier::Trait as IdentifierTrait;

use lagrange::Pair as LagrangePair;

pub struct Gradient<I>
    where I: IdentifierTrait
{
    pub bias: f64,
    pub alphas: Vec<LagrangePair<I>>,
}

impl<I> Gradient<I>
    where I: IdentifierTrait
{
    #[inline]
    pub fn new(bias: f64, alphas: Vec<LagrangePair<I>>) -> Self {
        Gradient {
            bias: bias,
            alphas: alphas,
        }
    }
}

impl<I> Default for Gradient<I>
    where I: IdentifierTrait
{
    #[inline]
    fn default() -> Self {
        Gradient {
            bias: 0.0,
            alphas: vec![],
        }
    }
}

impl<I> Mul<f64> for Gradient<I>
    where I: IdentifierTrait
{
    type Output = Self;

    fn mul(mut self, rhs: f64) -> Self::Output {
        self.mul_assign(rhs);
        self
    }
}

impl<I> MulAssign<f64> for Gradient<I>
    where I: IdentifierTrait
{
    fn mul_assign(&mut self, rhs: f64) {
        self.bias *= rhs;
        for pair in self.alphas.iter_mut() {
            pair.first.1 *= rhs;
            pair.second.1 *= rhs;
        }
    }
}

impl<I> PartialEq<Gradient<I>> for Gradient<I>
    where I: IdentifierTrait + PartialEq
{
    #[inline]
    fn eq(&self, other: &Gradient<I>) -> bool {
        if !self.bias.eq(&other.bias) {
            return false;
        }
        self.alphas.eq(&other.alphas)
    }
}

impl<I> fmt::Debug for Gradient<I>
    where I: IdentifierTrait + fmt::Debug
{
    fn fmt(&self, f: &mut ::std::fmt::Formatter) -> ::std::fmt::Result {
        let _ = write!(f, "{{ ");
        let _ = write!(f, "bias: {}, ", self.bias);
        let strings: Vec<_> = self.alphas.iter().map(|pair| format!("{:?}", pair)).collect();
        let _ = write!(f, "alphas: [{:?}]", strings.join(", "));
        let _ = write!(f, " }}");
        Ok(())
    }
}
