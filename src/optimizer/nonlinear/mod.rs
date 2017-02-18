// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Optimizers for non-linear model optimization.
//!
//! Non-linear SVM model optimization is based on finding the optimal solution to a
//! quadratic programming (QP) optimization problem.
//! The non-linear optimizers of this crate are based on the general concepts of John Platt's
//! [Sequential Minimal Optimization (SMO)](http://research.microsoft.com/~jplatt/smo.html)
//! algorithm, which breaks this large QP problem into a series of smallest possible QP problems
//! (i.e. dual problems), which then are solved analytically.

pub mod smo;

use example::nonlinear::Trait as ExampleTrait;
use model::binary::nonlinear::optimizable::Trait as ModelTrait;

pub struct Parameters {
    pub c: f64,
    pub tolerance: f64,
}

impl Default for Parameters {
    fn default() -> Self {
        // FIXME: are these good default values to begin with?
        Parameters {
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
