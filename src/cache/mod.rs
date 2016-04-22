pub mod hashmap;

use std::hash::Hash;

pub trait Trait {
    type Key: Clone + Eq + Hash;
    type Value;
    fn get_or_insert<F>(&mut self, key: Self::Key, f: F) -> &Self::Value
        where F: FnOnce() -> Self::Value;
}
