// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Models used to store linear binary problem solutions.

pub mod borrowed;
pub mod owned;

use crate::example::linear::LinearExample;
use crate::model::binary::BinaryModel;

/// A trait for linear binary models.
pub trait LinearBinaryModel: BinaryModel
where
    Self::Example: LinearExample,
{
    fn bias(&self) -> f64;
    fn weights(&self) -> &<Self::Example as LinearExample>::Weights;
}

pub mod optimizable {
    //! Models used to optimize linear binary problem solutions.

    use crate::example::linear::LinearExample;
    use crate::model::binary::linear::LinearBinaryModel;
    use crate::problem::binary::BinaryProblem;

    use crate::gradient::linear::LinearGradient;
    use crate::heuristic::linear::LinearSample;

    /// A trait for optimizable linear binary models.
    pub trait OptimizableLinearModel: LinearBinaryModel + BinaryProblem
    where
        Self::Example: LinearExample,
    {
        fn update(&mut self, gradient: LinearGradient<Self::Example>);

        fn sample(&self, identifier: &Self::Identifier) -> LinearSample {
            let label = self.label(identifier)
                .expect("identifier is guaranteed valid because it was obtained from this model's identifiers");
            let example = self.example(identifier)
                .expect("identifier is guaranteed valid because it was obtained from this model's identifiers");
            LinearSample {
                sign: self.sign(label),
                margin: self.margin(example),
            }
        }
    }
}
