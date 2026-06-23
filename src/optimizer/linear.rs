// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Optimizers for linear model optimization.
//!
//! Linear SVM model optimization is based on Gradient Descent (GD).
//!
//! All popular variants of Gradient Descent are supported:
//!
//! - Stochastic Gradient Descent (SGD) (via `parameters.batch_size = 2`)
//! - Mini-Batch Gradient Descent (via `parameters.batch_size = n`)
//! - Batch Gradient Descent (via `parameters.batch_size = usize::max_value()`)

pub mod perceptron;

use crate::example::linear::LinearExample;
use crate::model::binary::linear::optimizable::OptimizableLinearModel;

use crate::parameters::linear::LinearParameters;

impl Default for LinearParameters {
    fn default() -> Self {
        // FIXME: are these good default values to begin with?
        LinearParameters::new(2, 1.0, 0.0001).unwrap()
    }
}

pub trait LinearOptimizer<M>
where
    M: OptimizableLinearModel,
    M::Example: LinearExample,
{
    fn optimize(&mut self, model: M, parameters: LinearParameters) -> M;
}
