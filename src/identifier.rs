use std::hash::Hash;

/// A trait for identifying training examples.
pub trait Trait: Eq + Ord + Hash + Clone {}

impl<T> Trait for T where T: Eq + Ord + Hash + Clone {}
