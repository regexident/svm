// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Policies used to influence linear optimization updates.

pub mod simple;

use crate::example::linear::LinearExample;
use crate::model::binary::linear::LinearBinaryModel;

use crate::gradient::linear::Gradient;
use crate::policy::Action;

/// A trait for linear optimization policies.
pub trait LinearPolicy<M>
where
    M: LinearBinaryModel,
    M::Example: LinearExample,
{
    fn eval(
        &mut self,
        model: &M,
        gradient: Option<Gradient<M::Example>>,
    ) -> Action<Option<Gradient<M::Example>>>;
}

/// Due to a [bug in the type inference](https://github.com/rust-lang/rust/issues/24735) one may
/// need to explicitly specify all input parameter types when passing a closure as policy to LinearPolicy:
impl<M, F> LinearPolicy<M> for F
where
    M: LinearBinaryModel,
    M::Example: LinearExample,
    F: FnMut(&M, Option<Gradient<M::Example>>) -> Action<Option<Gradient<M::Example>>>,
{
    fn eval(
        &mut self,
        model: &M,
        gradient: Option<Gradient<M::Example>>,
    ) -> Action<Option<Gradient<M::Example>>> {
        self(model, gradient)
    }
}
