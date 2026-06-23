// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Policies used to influence non-linear optimization updates.

pub mod simple;

use crate::example::nonlinear::NonlinearExample;
use crate::model::binary::nonlinear::optimizable::OptimizableModel;

use crate::gradient::nonlinear::NonlinearGradient;
use crate::policy::Action;

/// A trait for non-linear optimization policies.
pub trait Policy<M>
where
    M: OptimizableModel,
    M::Example: NonlinearExample,
{
    fn eval(
        &mut self,
        model: &M,
        gradient: Option<NonlinearGradient<M::Identifier>>,
    ) -> Action<Option<NonlinearGradient<M::Identifier>>>;
}

/// Due to a [bug in the type inference](https://github.com/rust-lang/rust/issues/24735) one may
/// need to explicitly specify all input parameter types when passing a closure as policy to Policy:
impl<M, F> Policy<M> for F
where
    M: OptimizableModel,
    M::Example: NonlinearExample,
    F: FnMut(
        &M,
        Option<NonlinearGradient<M::Identifier>>,
    ) -> Action<Option<NonlinearGradient<M::Identifier>>>,
{
    fn eval(
        &mut self,
        model: &M,
        gradient: Option<NonlinearGradient<M::Identifier>>,
    ) -> Action<Option<NonlinearGradient<M::Identifier>>> {
        self(model, gradient)
    }
}
