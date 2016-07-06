use std::fmt;
use std::ops::{Mul, MulAssign};

use example::linear::Trait as ExampleTrait;
use weights::Trait as WeightsTrait;
use model::binary::Trait as ModelTrait;
use model::binary::linear::optimizable::Trait as LinearModelTrait;

pub struct Gradient<E>
    where E: ExampleTrait
{
    pub bias: f64,
    pub weights: E::Weights,
}

impl<E> Gradient<E>
    where E: ExampleTrait
{
    #[inline]
    pub fn new(bias: f64, weights: E::Weights) -> Self {
        Gradient {
            bias: bias,
            weights: weights,
        }
    }
}

impl<E> Default for Gradient<E>
    where E: ExampleTrait
{
    #[inline]
    fn default() -> Self {
        Gradient {
            bias: 0.0,
            weights: <E as ExampleTrait>::Weights::default(),
        }
    }
}

impl<E> Mul<f64> for Gradient<E>
    where E: ExampleTrait,
          E::Weights: MulAssign<f64>
{
    type Output = Self;

    fn mul(mut self, rhs: f64) -> Self::Output {
        self.mul_assign(rhs);
        self
    }
}

impl<E> MulAssign<f64> for Gradient<E>
    where E: ExampleTrait,
          E::Weights: MulAssign<f64>
{
    fn mul_assign(&mut self, rhs: f64) {
        self.bias *= rhs;
        self.weights *= rhs;
    }
}

impl<E> PartialEq<Gradient<E>> for Gradient<E>
    where E: ExampleTrait,
          E::Weights: PartialEq
{
    #[inline]
    fn eq(&self, other: &Gradient<E>) -> bool {
        self.bias.eq(&other.bias) && self.weights.eq(&other.weights)
    }
}

impl<E> fmt::Debug for Gradient<E>
    where E: ExampleTrait,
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

#[cfg(test)]
mod test {
    use expectest::prelude::*;

    use super::*;

    use std::iter::FromIterator;

    use vector::dense::Vector;
    use problem::binary::owned::Problem as OwnedProblem;
    use model::binary::linear::borrowed::Model as BorrowedModel;

    type Example = Vector<f64>;

    #[test]
    fn new() {
        let bias = 42.0;
        let weights = dense_vec![0.1, 0.2, 0.3];
        let subject: Gradient<Example> = Gradient::new(bias, weights.clone());
        expect!(subject.bias).to(be_equal_to(bias));
        expect!(subject.weights).to(be_equal_to(weights));
    }

    #[test]
    fn default() {
        let subject: Gradient<Example> = Gradient::default();
        expect!(subject.bias).to(be_equal_to(0.0));
        expect!(subject.weights).to(be_equal_to(dense_vec![]));
    }

    #[test]
    fn mul() {
        let gradient: Gradient<Example> = Gradient::new(42.0, dense_vec![0.1, 0.2, 0.3]);
        let subject = gradient * 2.0;
        expect!(subject.bias).to(be_close_to(84.0).delta(0.0001));
        expect!(subject.weights).to(be_equal_to(dense_vec![0.2, 0.4, 0.6]));
    }

    #[test]
    fn eq() {
        let other: Gradient<Example> = Gradient::default();
        let subject: Gradient<Example> = Gradient::new(42.0, dense_vec![0.1, 0.2, 0.3]);
        expect!(&subject).to(be_equal_to(&subject));
        expect!(&subject).to_not(be_equal_to(&other));
    }
}
