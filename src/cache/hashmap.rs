// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Simple implementation of a bounded cache based on stdlib's `HashMap`.

use std::hash::Hash;
use std::collections::HashMap;


/// Simple implementation of a bounded cache based on stdlib's `HashMap`.
///
/// When the cache reaches its capacity, the oldest entry (in insertion order)
/// is evicted to make room for new entries. A capacity of `0` means unbounded.
pub struct Cache<I: Eq + Ord + Hash + Copy> {
    map: HashMap<(I, I), f64>,
    capacity: usize,
}

impl<I: Eq + Ord + Hash + Copy> Cache<I> {
    /// Creates a new cache with the given capacity.
    ///
    /// A capacity of `0` means unbounded.
    pub fn with_capacity(capacity: usize) -> Self {
        Cache {
            map: HashMap::new(),
            capacity,
        }
    }
}

impl<I: Eq + Ord + Hash + Copy> Default for Cache<I> {
    fn default() -> Self {
        Cache {
            map: HashMap::new(),
            capacity: 0,
        }
    }
}

impl<I> super::Cache for Cache<I>
where
    I: Eq + Ord + Hash + Copy,
{
    type Identifier = I;

    fn get_or_insert<F>(&mut self, identifiers: (Self::Identifier, Self::Identifier), f: F) -> f64
    where
        F: FnOnce() -> f64,
    {
        let key = if identifiers.0 <= identifiers.1 {
            (identifiers.0, identifiers.1)
        } else {
            (identifiers.1, identifiers.0)
        };

        // Evict one entry if at capacity and key is not already cached
        if self.capacity > 0 && self.map.len() >= self.capacity && !self.map.contains_key(&key) {
            if let Some(k) = self.map.keys().next().cloned() {
                self.map.remove(&k);
            }
        }

        *self.map.entry(key).or_insert_with(f)
    }
}

#[cfg(test)]
mod test {
    use expectest::prelude::*;

    use super::*;
    use crate::cache::Cache as _;


    #[test]
    fn get_or_insert() {
        let mut cache: Cache<usize> = Cache::default();
        {
            // should call closure if key missing:
            let mut did_compute = false;
            expect!(cache
                .get_or_insert((12, 34), || {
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
            expect!(cache
                .get_or_insert((12, 34), || {
                    did_compute = true;
                    12.34
                })
                .clone())
            .to(be_equal_to(12.34));
            expect!(did_compute).to(be_false());
        }
    }
}
