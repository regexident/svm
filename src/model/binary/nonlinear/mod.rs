// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Models used to store non-linear binary problem solutions.

pub mod borrowed;
pub mod owned;

use kernel::Trait as KernelTrait;
use model::binary::Trait as ModelTrait;
use problem::binary::Trait as BinaryProblemTrait;

/// A trait for non-linear binary models.
pub trait Trait: ModelTrait + BinaryProblemTrait {
    type Kernel: KernelTrait<Self::Example>;

    fn kernel(&self) -> &Self::Kernel;
    fn bias(&self) -> f64;

    fn alpha(&self, identifier: &Self::Identifier) -> f64;
}

pub mod optimizable {
    //! Models used to optimize non-linear binary problem solutions.

    use example::nonlinear::Trait as ExampleTrait;
    use model::binary::nonlinear::Trait as NonlinearModelTrait;

    use gradient::nonlinear::Gradient;

    /// A trait for optimizable non-linear binary models.
    pub trait Trait: NonlinearModelTrait
        where Self::Example: ExampleTrait
    {
        fn update(&mut self, gradient: Gradient<Self::Identifier>);
    }
}
