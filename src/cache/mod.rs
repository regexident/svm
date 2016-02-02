use std::hash::Hash;

pub mod hashmap;

pub trait Cache<K, V>
where K: Clone + Eq + Hash {
    fn get_or_insert<F>(&mut self, key: K, f: F) -> &V
    where F: FnOnce() -> V;
}
