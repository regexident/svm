// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Models used to store linear binary problem solutions.

pub mod borrowed;
pub mod owned;

use crate::example::linear::Trait as ExampleTrait;
use crate::model::binary::Trait as ModelTrait;

/// A trait for linear binary models.
pub trait Trait: ModelTrait
where
    Self::Example: ExampleTrait,
{
    fn bias(&self) -> f64;
    fn weights(&self) -> &<Self::Example as ExampleTrait>::Weights;
}

pub mod optimizable {
    //! Models used to optimize linear binary problem solutions.

    use crate::example::linear::Trait as ExampleTrait;
    use crate::model::binary::linear::Trait as LinearModelTrait;
    use crate::problem::binary::Trait as ProblemTrait;

    use crate::gradient::linear::Gradient;
    use crate::heuristic::linear::Sample;

    /// A trait for optimizable linear binary models.
    pub trait Trait: LinearModelTrait + ProblemTrait
    where
        Self::Example: ExampleTrait,
    {
        fn update(&mut self, gradient: Gradient<Self::Example>);

        fn sample(&self, identifier: &Self::Identifier) -> Sample {
            let label = self.label(identifier);
            let example = self.example(identifier);
            Sample {
                sign: self.sign(label),
                margin: self.margin(example),
            }
        }
    }
}
