// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Policies used to influence optimization updates.

pub mod linear;
pub mod nonlinear;

#[derive(Clone, PartialEq, Debug)]
pub enum Action<S> {
    Continue(S),
    Stop,
}
