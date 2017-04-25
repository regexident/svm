// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Simple implementation of a non-evicting cache based on stdlib's `HashMap`.

use std::collections::HashMap;

use cache::Trait as CacheTrait;
use identifier::Trait as IdentifierTrait;

/// Simple implementation of a non-evicting cache based on stdlib's `HashMap`.
#[derive(Default)]
pub struct Cache<I: IdentifierTrait>(HashMap<(I, I), f64>);

impl<I> CacheTrait for Cache<I>
    where I: IdentifierTrait
{
    type Identifier = I;

    #[cfg_attr(feature="flame_it", flame)]
    #[cfg_attr(feature="inline_it", inline)]
    fn get_or_insert<F>(&mut self, identifiers: (Self::Identifier, Self::Identifier), f: F) -> f64
        where F: FnOnce() -> f64
    {
        let key = if identifiers.0 <= identifiers.1 {
            (identifiers.0, identifiers.1)
        } else {
            (identifiers.1, identifiers.0)
        };
        *self.0.entry(key).or_insert_with(f)
    }
}

#[cfg(test)]
mod test {
    use expectest::prelude::*;

    use super::*;

    use cache::Trait as CacheTrait;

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
