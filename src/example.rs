// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Example types for SVM training.
//!
//! The [`Trait`] defines the minimal interface for training examples.
//! Types must provide:
//! - `dot_product()`: Similarity measure (for kernel evaluation)
//! - `Clone`: Examples are referenced throughout optimization
//!
//! ## Vector Examples
//!
//! The [`vector`] module provides blanket implementations for any type
//! implementing `Vector + VectorAssignOps + Dot` from the `vectors` crate.
//! This means dense and sparse vectors work automatically.
//!
//! ## Custom Examples
//!
//! For non-vector data (strings, graphs, etc.):
//! 1. Implement `Trait` with appropriate `dot_product()`
//! 2. Implement custom kernel instead of using dot product
//!
//! See examples: `custom_string_kernel.rs`, `graph_kernel.rs`

pub mod vector;

/// A trait for training examples used in classification training.
pub trait Trait: Clone {
    type Scalar;

    fn dot_product(&self, rhs: &Self) -> Self::Scalar;
}

/// Examples for linear classification training.
pub mod linear {
    use crate::example::Trait as ExampleTrait;
    use crate::weights::Trait as WeightsTrait;

    /// A trait for training examples used in linear classification training.
    pub trait Trait: ExampleTrait + Default {
        /// Weights used by linear classification models.
        type Weights: WeightsTrait<Self>;
    }
}

/// Examples for non-linear classification training.
pub mod nonlinear {
    use crate::example::Trait as ExampleTrait;

    /// A trait for training examples used in non-linear classification training.
    pub trait Trait: ExampleTrait {}
}
