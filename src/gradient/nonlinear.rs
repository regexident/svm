// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! NonlinearGradients used in non-linear classification training.
//!
//! In case of a non-linear model its gradient describes basically a change of the
//! [model](../../model/binary/nonlinear/index.html)'s `bias` constant and `alphas` values.

use std::fmt;
use std::hash::Hash;
use std::ops::{Mul, MulAssign};

use crate::lagrange::Multiplier as LagrangeMultiplier;

/// NonlinearGradient used to specify the direction and amount of change performed
/// by an optimization step in non-linear classification training.
#[derive(Default, PartialEq)]
pub struct NonlinearGradient<I>
where
    I: Eq + Ord + Hash + Copy,
{
    bias: f64,
    alphas: Vec<LagrangeMultiplier<I>>,
}

impl<I> NonlinearGradient<I>
where
    I: Eq + Ord + Hash + Copy,
{
    /// Creates a new NonlinearGradient with given `bias` and `alphas` delta values.
    pub fn new(bias: f64, alphas: Vec<LagrangeMultiplier<I>>) -> Self {
        NonlinearGradient { bias, alphas }
    }

    pub fn bias(&self) -> f64 {
        self.bias
    }

    pub fn alphas(&self) -> &[LagrangeMultiplier<I>] {
        &self.alphas
    }
}

impl<I> Mul<f64> for NonlinearGradient<I>
where
    I: Eq + Ord + Hash + Copy,
{
    type Output = Self;

    fn mul(mut self, rhs: f64) -> Self::Output {
        self.mul_assign(rhs);
        self
    }
}

impl<I> MulAssign<f64> for NonlinearGradient<I>
where
    I: Eq + Ord + Hash + Copy,
{
    fn mul_assign(&mut self, rhs: f64) {
        self.bias *= rhs;
        for multiplier in &mut self.alphas {
            *multiplier *= rhs;
        }
    }
}

impl<I> fmt::Debug for NonlinearGradient<I>
where
    I: Eq + Ord + Hash + Copy + fmt::Debug,
{
    fn fmt(&self, f: &mut ::std::fmt::Formatter) -> ::std::fmt::Result {
        write!(f, "{{ ")?;
        write!(f, "bias: {}, ", self.bias)?;
        let strings: Vec<_> = self
            .alphas
            .iter()
            .map(|multiplier| format!("{:?}", multiplier))
            .collect();
        write!(f, "alphas: [{:?}]", strings.join(", "))?;
        write!(f, " }}")
    }
}
