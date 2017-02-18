// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Examples used for training models.
//!
//! [Vector](../vector/index.html) examples are the off-the-shelf choice when it
//! comes to Support Vector Machines (SVM), as their name might already hint at.
//!
//! One is however by no means limited to vector based SVM models. Generally every example type
//! that satisfies either [`example::linear::Trait`](linear/trait.Trait.html) (for linear
//! optimization) or [`example::nonlinear::Trait`](nonlinear/trait.Trait.html) (for non-linear
//! optimization) can be used with the optimizers found in this crate.

pub mod vector;

/// A trait for training examples used in classification training.
pub trait Trait: Clone {}

/// Examples for linear classification training.
pub mod linear {
    use example::Trait as ExampleTrait;
    use weights::Trait as WeightsTrait;

    /// A trait for training examples used in linear classification training.
    pub trait Trait: ExampleTrait + Default {
        /// Weights used by linear classification models.
        type Weights: WeightsTrait<Self>;
    }
}

/// Examples for non-linear classification training.
pub mod nonlinear {
    use example::Trait as ExampleTrait;

    /// A trait for training examples used in non-linear classification training.
    pub trait Trait: ExampleTrait {}
}
