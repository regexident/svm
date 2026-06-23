// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Caches used by nonlinear optimizers.
//!
//! General non-linear SVM model optimization is of a complexity of `O(n^2)` in both PSPACE,
//! as well as PTIME, due to being a kind of quadratic programming (QP) problem.
//! While the amount off memory required by SMO-based optimizers (as implemented by this crate) is
//! linear in size of the training set, or in case of streaming optimizers even constant in size,
//! the SMO's computational complexity remains quadratic, due to pair-wise kernel computations
//! on the training set. In order to not re-calculate kernels over and over for example-pairs
//! that had already been visited, the use of a cache is recommended.

pub mod hashmap;

use identifier::Trait as IdentifierTrait;

/// A trait for caching of kernel computations during non-linear optimization.
pub trait Trait {
    /// The examples' identifier
    type Identifier: IdentifierTrait;

    /// Retreive the cached kernel computation between the pair of examples associated by
    /// `identifiers`, or if not found calculate it on-the-fly and cache it for later retreival.
    fn get_or_insert<F>(&mut self, identifiers: (Self::Identifier, Self::Identifier), f: F) -> f64
    where
        F: FnOnce() -> f64;
}
