use std::hash::Hash;

pub trait Trait: Eq + Hash + Clone {}

impl<T> Trait for T where T: Eq + Hash + Clone {}
