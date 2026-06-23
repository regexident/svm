// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! LinearGradients used in linear classification training.
//!
//! In case of a linear model its gradient describes basically a change of the
//! [model](../../model/binary/linear/index.html)'s `bias` constant and `weights` vector.

use std::fmt;
use std::ops::{Mul, MulAssign};

use crate::example::linear::LinearExample;

/// LinearGradient used to specify the direction and amount of change performed
/// by an optimization step in linear classification training.
#[derive(Default)]
pub struct LinearGradient<E>
where
    E: LinearExample,
{
    /// Bias delta.
    pub bias: f64,
    /// Weights delta.
    pub weights: E::Weights,
}

impl<E> LinearGradient<E>
where
    E: LinearExample,
{
    /// Creates a new LinearGradient with given `bias` and `weights` delta values.
    pub fn new(bias: f64, weights: E::Weights) -> Self {
        LinearGradient { bias, weights }
    }
}

impl<E> Mul<f64> for LinearGradient<E>
where
    E: LinearExample,
    E::Weights: MulAssign<f64>,
{
    type Output = Self;

    fn mul(mut self, rhs: f64) -> Self::Output {
        self.mul_assign(rhs);
        self
    }
}

impl<E> MulAssign<f64> for LinearGradient<E>
where
    E: LinearExample,
    E::Weights: MulAssign<f64>,
{
    fn mul_assign(&mut self, rhs: f64) {
        self.bias *= rhs;
        self.weights *= rhs;
    }
}

impl<E> PartialEq<LinearGradient<E>> for LinearGradient<E>
where
    E: LinearExample,
    E::Weights: PartialEq,
{
    fn eq(&self, other: &LinearGradient<E>) -> bool {
        self.bias.eq(&other.bias) && self.weights.eq(&other.weights)
    }
}

impl<E> fmt::Debug for LinearGradient<E>
where
    E: LinearExample,
    E::Weights: fmt::Debug,
{
    fn fmt(&self, f: &mut ::std::fmt::Formatter) -> ::std::fmt::Result {
        write!(f, "{{ ")?;
        write!(f, "bias: {}, ", self.bias)?;
        write!(f, "weights: {:?}", self.weights)?;
        write!(f, " }}")
    }
}

#[cfg(test)]
mod test {
    use expectest::prelude::*;

    use super::*;

    use vectors::dense::DenseVec;

    type Example = DenseVec<f64>;

    #[test]
    fn new() {
        let bias = 42.0;
        let weights = dense_vec![0.1, 0.2, 0.3];
        let subject: LinearGradient<Example> = LinearGradient::new(bias, weights.clone());
        expect!(subject.bias).to(be_equal_to(bias));
        expect!(subject.weights).to(be_equal_to(weights));
    }

    #[test]
    fn default() {
        let subject: LinearGradient<Example> = LinearGradient::default();
        expect!(subject.bias).to(be_equal_to(0.0));
        expect!(subject.weights).to(be_equal_to(dense_vec![]));
    }

    #[test]
    fn mul() {
        let gradient: LinearGradient<Example> =
            LinearGradient::new(42.0, dense_vec![0.1, 0.2, 0.3]);
        let subject = gradient * 2.0;
        expect!(subject.bias).to(be_close_to(84.0).delta(0.0001));
        expect!(subject.weights).to(be_equal_to(dense_vec![0.2, 0.4, 0.6]));
    }

    #[test]
    fn eq() {
        let other: LinearGradient<Example> = LinearGradient::default();
        let subject: LinearGradient<Example> = LinearGradient::new(42.0, dense_vec![0.1, 0.2, 0.3]);
        expect!(&subject).to(be_equal_to(&subject));
        expect!(&subject).to_not(be_equal_to(&other));
    }
}
