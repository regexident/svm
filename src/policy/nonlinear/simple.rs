// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Simple policy used to influence non-linear optimization updates.

use crate::example::nonlinear::NonlinearExample;
use crate::model::binary::nonlinear::optimizable::OptimizableModel;

use crate::gradient::nonlinear::NonlinearGradient;
use crate::policy::Action;

/// Simple policy used to influence non-linear optimization updates.
///
/// The optimization is made to stop after `max_passes` passes without an update.
pub struct SimpleNonlinearPolicy {
    passes: usize,
    max_passes: usize,
}

impl SimpleNonlinearPolicy {
    pub fn new(max_passes: usize) -> Self {
        SimpleNonlinearPolicy {
            passes: 0,
            max_passes,
        }
    }
}

impl Default for SimpleNonlinearPolicy {
    fn default() -> SimpleNonlinearPolicy {
        SimpleNonlinearPolicy::new(100)
    }
}

impl<M> super::Policy<M> for SimpleNonlinearPolicy
where
    M: OptimizableModel,
    M::Example: NonlinearExample,
{
    fn eval(
        &mut self,
        _model: &M,
        gradient: Option<NonlinearGradient<M::Identifier>>,
    ) -> Action<Option<NonlinearGradient<M::Identifier>>> {
        if gradient.is_none() {
            self.passes += 1;
        } else {
            self.passes = 0;
        }
        if self.passes >= self.max_passes {
            return Action::Stop;
        }
        Action::Continue(gradient)
    }
}
