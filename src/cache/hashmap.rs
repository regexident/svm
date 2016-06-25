use std::collections::HashMap;
use std::hash::Hash;

use cache::Trait as CacheTrait;

pub struct Cache<K, V>
    where K: Clone + Eq + Hash
{
    map: HashMap<K, V>,
}

impl<K, V> Cache<K, V>
    where K: Clone + Eq + Hash
{
    #[inline]
    pub fn new() -> Self {
        Cache { map: HashMap::new() }
    }
}

impl<K, V> CacheTrait for Cache<K, V>
    where K: Clone + Eq + Hash
{
    type Key = K;
    type Value = V;
    #[inline]
    fn get_or_insert<F>(&mut self, key: K, f: F) -> &V
        where F: FnOnce() -> V
    {
        self.map.entry(key).or_insert_with(f)
    }
}

#[cfg(test)]
mod test {
    use expectest::prelude::*;

    use super::*;

    use cache::Trait as CacheTrait;

    #[test]
    fn get_or_insert() {
        let mut cache: Cache<usize, f64> = Cache::new();
        {
            // should call closure if key missing:
            let mut did_compute = false;
            expect!(cache.get_or_insert(42, || {
                        did_compute = true;
                        12.34
                    })
                    .clone())
                .to(be_equal_to(12.34));
            expect!(did_compute).to(be_true());
        }
        {
            // should not call closure if key exists:
            let mut did_compute = false;
            expect!(cache.get_or_insert(42, || {
                        did_compute = true;
                        12.34
                    })
                    .clone())
                .to(be_equal_to(12.34));
            expect!(did_compute).to(be_false());
        }
    }
}
