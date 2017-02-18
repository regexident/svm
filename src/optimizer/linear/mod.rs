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

use example::linear::Trait as ExampleTrait;
use model::binary::linear::optimizable::Trait as ModelTrait;

pub struct Parameters {
    pub batch_size: usize,
    pub c: f64,
    pub tolerance: f64,
}

impl Default for Parameters {
    fn default() -> Self {
        // FIXME: are these good default values to begin with?
        Parameters {
            batch_size: 2,
            c: 1.0,
            tolerance: 0.0001,
        }
    }
}

pub trait Trait<M>
    where M: ModelTrait,
          M::Example: ExampleTrait
{
    fn optimize(&mut self, model: M, parameters: Parameters) -> M;
}
