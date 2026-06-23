// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Gradients used in non-linear classification training.
//!
//! In case of a non-linear model its gradient describes basically a change of the
//! [model](../../model/binary/nonlinear/index.html)'s `bias` constant and `alphas` values.

use std::fmt;
use std::ops::{Mul, MulAssign};

use identifier::Trait as IdentifierTrait;

use lagrange::Multiplier as LagrangeMultiplier;

/// Gradient used to specify the direction and amount of change performed
/// by an optimization step in non-linear classification training.
#[derive(Default, PartialEq)]
pub struct Gradient<I>
where
    I: IdentifierTrait,
{
    pub bias: f64,
    pub alphas: Vec<LagrangeMultiplier<I>>,
}

impl<I> Gradient<I>
where
    I: IdentifierTrait,
{
    /// Creates a new Gradient with given `bias` and `alphas` delta values.
    #[cfg_attr(feature = "inline_it", inline)]
    pub fn new(bias: f64, alphas: Vec<LagrangeMultiplier<I>>) -> Self {
        Gradient {
            bias: bias,
            alphas: alphas,
        }
    }
}

impl<I> Mul<f64> for Gradient<I>
where
    I: IdentifierTrait,
{
    type Output = Self;

    fn mul(mut self, rhs: f64) -> Self::Output {
        self.mul_assign(rhs);
        self
    }
}

impl<I> MulAssign<f64> for Gradient<I>
where
    I: IdentifierTrait,
{
    fn mul_assign(&mut self, rhs: f64) {
        self.bias *= rhs;
        for multiplier in &mut self.alphas {
            multiplier.alpha *= rhs;
        }
    }
}

impl<I> fmt::Debug for Gradient<I>
where
    I: IdentifierTrait + fmt::Debug,
{
    fn fmt(&self, f: &mut ::std::fmt::Formatter) -> ::std::fmt::Result {
        let _ = write!(f, "{{ ");
        let _ = write!(f, "bias: {}, ", self.bias);
        let strings: Vec<_> = self
            .alphas
            .iter()
            .map(|multiplier| format!("{:?}", multiplier))
            .collect();
        let _ = write!(f, "alphas: [{:?}]", strings.join(", "));
        let _ = write!(f, " }}");
        Ok(())
    }
}
