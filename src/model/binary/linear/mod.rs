// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Models used to store linear binary problem solutions.

pub mod borrowed;
pub mod owned;

use example::linear::Trait as ExampleTrait;
use model::binary::Trait as ModelTrait;

/// A trait for linear binary models.
pub trait Trait: ModelTrait
    where Self::Example: ExampleTrait
{
    fn bias(&self) -> f64;
    fn weights(&self) -> &<Self::Example as ExampleTrait>::Weights;
}

pub mod optimizable {
    //! Models used to optimize linear binary problem solutions.

    use example::linear::Trait as ExampleTrait;
    use model::binary::linear::Trait as LinearModelTrait;
    use problem::binary::Trait as ProblemTrait;

    use gradient::linear::Gradient;

    /// A trait for optimizable linear binary models.
    pub trait Trait: LinearModelTrait + ProblemTrait
        where Self::Example: ExampleTrait
    {
        fn update(&mut self, gradient: Gradient<Self::Example>);
    }
}
