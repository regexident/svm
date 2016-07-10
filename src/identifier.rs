use std::hash::Hash;

pub trait Trait: Eq + Ord + Hash + Clone {}

impl<T> Trait for T where T: Eq + Ord + Hash + Clone {}
