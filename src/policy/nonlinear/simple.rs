// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Simple policy used to influence non-linear optimization updates.

use example::nonlinear::Trait as ExampleTrait;
use model::binary::nonlinear::optimizable::Trait as ModelTrait;
use policy::nonlinear::Trait;

use gradient::nonlinear::Gradient;
use policy::Action;

/// Simple policy used to influence non-linear optimization updates.
///
/// The optimization is made to stop after `max_passes` passes without an update.
pub struct Policy {
    passes: usize,
    max_passes: usize,
}

impl Policy {
    #[cfg_attr(feature="inline_it", inline)]
    pub fn new(max_passes: usize) -> Self {
        Policy {
            passes: 0,
            max_passes: max_passes,
        }
    }
}

impl Default for Policy {
    fn default() -> Policy {
        Policy::new(100)
    }
}

impl<M> Trait<M> for Policy
    where M: ModelTrait,
          M::Example: ExampleTrait
{
    #[cfg_attr(feature="flame_it", flame)]
    #[cfg_attr(feature="inline_it", inline)]
    fn eval(&mut self,
            _model: &M,
            gradient: Option<Gradient<M::Identifier>>)
            -> Action<Option<Gradient<M::Identifier>>> {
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
