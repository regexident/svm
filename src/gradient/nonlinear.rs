use std::fmt;
use std::ops::{Mul, MulAssign};

use identifier::Trait as IdentifierTrait;
use example::nonlinear::Trait as ExampleTrait;
use model::binary::nonlinear::optimizable::Trait as ModelTrait;

pub struct Gradient<I>
    where I: IdentifierTrait
{
    pub bias: f64,
    pub alphas: Vec<(I, f64)>,
}

impl<I> Gradient<I>
    where I: IdentifierTrait
{
    #[inline]
    pub fn new(bias: f64, alphas: Vec<(I, f64)>) -> Self {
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
        for alpha in self.alphas.iter_mut() {
            alpha.1 *= rhs;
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
        let _ = write!(f, "alphas: {:?}", self.alphas.len());
        let _ = write!(f, " }}");
        Ok(())
    }
}

#[cfg(test)]
mod test {
    use expectest::prelude::*;

    use super::*;

    use std::iter::FromIterator;

    use vector::dense::Vector;
    use problem::binary::owned::Problem as OwnedProblem;
    use model::binary::linear::borrowed::Model as BorrowedModel;

    type Identifier = usize;

    #[test]
    fn new() {
        let bias = 42.0;
        let alphas = vec![(1, 0.1), (2, 0.2), (3, 0.3)];
        let subject: Gradient<Identifier> = Gradient::new(bias, alphas.clone());
        expect!(subject.bias).to(be_equal_to(bias));
        expect!(subject.alphas).to(be_equal_to(alphas));
    }

    #[test]
    fn default() {
        let subject: Gradient<Identifier> = Gradient::default();
        expect!(subject.bias).to(be_equal_to(0.0));
        expect!(subject.alphas).to(be_equal_to(vec![]));
    }

    #[test]
    fn mul() {
        let gradient: Gradient<Identifier> = Gradient::new(42.0,
                                                           vec![(1, 0.1), (2, 0.2), (3, 0.3)]);
        let subject = gradient * 2.0;
        expect!(subject.bias).to(be_equal_to(84.0));
        expect!(subject.alphas).to(be_equal_to(vec![(1, 0.2), (2, 0.4), (3, 0.6)]));
    }

    #[test]
    fn eq() {
        let other: Gradient<Identifier> = Gradient::default();
        let subject: Gradient<Identifier> = Gradient::new(42.0, vec![(1, 0.1), (2, 0.2), (3, 0.3)]);
        expect!(&subject).to(be_equal_to(&subject));
        expect!(&subject).to_not(be_equal_to(&other));
    }
}
