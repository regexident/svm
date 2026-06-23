// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Simple policy used to influence linear optimization updates.

use std::ops::MulAssign;

use crate::example::linear::LinearExample;
use crate::model::binary::linear::LinearBinaryModel;
use crate::policy::linear::LinearPolicy;

use crate::gradient::linear::LinearGradient;
use crate::policy::Action;

/// Simple policy used to influence linear optimization updates.
///
/// This policy applies the given gradient to a model
/// with a `eta` which starts at `max_eta` and gets reduced down to `0.0`
/// linearly over the span of `max_epochs` epochs.
///
/// The optimization is made to stop after `max_epochs` epochs.
pub struct SimpleLinearPolicy {
    max_eta: f64,
    epoch: usize,
    max_epochs: usize,
}

impl SimpleLinearPolicy {
    pub fn new(max_eta: f64, max_epochs: usize) -> Self {
        SimpleLinearPolicy {
            max_eta,
            epoch: 0,
            max_epochs,
        }
    }
}

impl Default for SimpleLinearPolicy {
    fn default() -> SimpleLinearPolicy {
        SimpleLinearPolicy::new(0.1, 100)
    }
}

impl<M> LinearPolicy<M> for SimpleLinearPolicy
where
    M: LinearBinaryModel,
    M::Example: LinearExample,
    <M::Example as LinearExample>::Weights: MulAssign<f64>,
{
    fn eval(
        &mut self,
        _model: &M,
        gradient: Option<LinearGradient<M::Example>>,
    ) -> Action<Option<LinearGradient<M::Example>>> {
        gradient.map_or(Action::Stop, |mut gradient| {
            let c: f64 = self.epoch as f64;
            let m: f64 = self.max_epochs as f64;
            let eta = self.max_eta * (1.0 - (c / m));
            gradient *= eta;
            self.epoch += 1;
            if self.epoch >= self.max_epochs {
                return Action::Stop;
            }
            Action::Continue(Some(gradient))
        })
    }
}
