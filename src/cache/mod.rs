/// Simple implementation of a cache based on stdlib's `HashMap`.
pub mod hashmap;

use identifier::Trait as IdentifierTrait;

/// A trait for caching of kernel computations during non-linear optimization.
pub trait Trait {
    /// The examples' identifier
    type Identifier: IdentifierTrait;

    /// Retreive the cached kernel computation between the pair of examples associated by
    /// `identifiers`, or if not found calculate it on-the-fly and cache it for later retreival.
    fn get_or_insert<F>(&mut self, identifiers: (Self::Identifier, Self::Identifier), f: F) -> f64
        where F: FnOnce() -> f64;
}
