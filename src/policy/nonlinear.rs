// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Policies used to influence non-linear optimization updates.

pub mod simple;

use crate::example::nonlinear::Trait as ExampleTrait;
use crate::model::binary::nonlinear::optimizable::Trait as ModelTrait;

use crate::gradient::nonlinear::Gradient;
use crate::policy::Action;

/// A trait for non-linear optimization policies.
pub trait Trait<M>
where
    M: ModelTrait,
    M::Example: ExampleTrait,
{
    fn eval(
        &mut self,
        model: &M,
        gradient: Option<Gradient<M::Identifier>>,
    ) -> Action<Option<Gradient<M::Identifier>>>;
}

/// Due to a [bug in the type inference](https://github.com/rust-lang/rust/issues/24735) one may
/// need to explicitly specify all input parameter types when passing a closure as policy to Trait:
impl<M, F> Trait<M> for F
where
    M: ModelTrait,
    M::Example: ExampleTrait,
    F: FnMut(&M, Option<Gradient<M::Identifier>>) -> Action<Option<Gradient<M::Identifier>>>,
{
    fn eval(
        &mut self,
        model: &M,
        gradient: Option<Gradient<M::Identifier>>,
    ) -> Action<Option<Gradient<M::Identifier>>> {
        self(model, gradient)
    }
}
