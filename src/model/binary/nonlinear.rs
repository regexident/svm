// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Models used to store non-linear binary problem solutions.

pub mod borrowed;
pub mod owned;

use crate::example::nonlinear::Trait as ExampleTrait;
use crate::kernel::Trait as KernelTrait;
use crate::model::binary::Trait as ModelTrait;
use crate::problem::binary::Trait as ProblemTrait;

/// A trait for non-linear binary models.
pub trait Trait: ModelTrait + ProblemTrait
where
    Self::Example: ExampleTrait,
{
    type Kernel: KernelTrait<Self::Example>;

    fn kernel(&self) -> &Self::Kernel;
    fn bias(&self) -> f64;

    fn alpha(&self, identifier: &Self::Identifier) -> f64;
}

pub mod optimizable {
    //! Models used to optimize non-linear binary problem solutions.

    use crate::example::nonlinear::Trait as ExampleTrait;
    use crate::model::binary::nonlinear::Trait as NonlinearModelTrait;

    use crate::gradient::nonlinear::Gradient;
    use crate::heuristic::nonlinear::Sample;

    /// A trait for optimizable non-linear binary models.
    pub trait Trait: NonlinearModelTrait
    where
        Self::Example: ExampleTrait,
    {
        fn update(&mut self, gradient: Gradient<Self::Identifier>);

        fn sample(&self, identifier: &Self::Identifier) -> Sample {
            let label = self.label(&identifier);
            let example = self.example(&identifier);
            Sample {
                sign: self.sign(label),
                alpha: self.alpha(&identifier),
                margin: self.margin(example),
            }
        }
    }
}
