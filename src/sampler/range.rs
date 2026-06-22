// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Topics used to define problems and/or models for.

use std::ops::Range;

use rand::{self, Rng};

use crate::sampler::Trait;

/// Sampler for models with range-based identifier-sets.
pub struct Sampler {
    identifiers: Range<usize>,
}

impl Sampler {
    pub fn new(identifiers: Range<usize>) -> Self {
        Sampler {
            identifiers: identifiers,
        }
    }
}

impl Trait for Sampler {
    type Identifier = usize;

    fn len(&self) -> usize {
        self.identifiers.len()
    }

    fn one(&self) -> Self::Identifier {
        let Range { start, end } = self.identifiers.clone();
        rand::thread_rng().gen_range::<Self::Identifier>(start, end)
    }

    fn multi(&self, count: usize) -> Vec<Self::Identifier> {
        let mut rng = rand::thread_rng();
        rand::sample(&mut rng, self.identifiers.clone(), count)
    }
}
