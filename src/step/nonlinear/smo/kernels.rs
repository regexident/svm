// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

use crate::cache::Cache;
use crate::example::nonlinear::NonlinearExample;
use crate::kernel::Kernel;
use std::hash::Hash;

pub struct SmoKernelsInput<'a, I, E, K, C>
where
    I: 'a + Eq + Ord + Hash + Copy,
    E: 'a + NonlinearExample,
    K: 'a + Kernel<E>,
    C: 'a + Cache<Identifier = I>,
{
    pub identifiers: &'a (I, I),
    pub examples: (&'a E, &'a E),
    pub kernel: &'a K,
    pub cache: &'a mut C,
}

pub struct SmoKernelsOutput {
    pub eta: f64,
    pub ii: f64,
    pub ij: f64,
    pub jj: f64,
}

pub struct Kernels;

impl Kernels {
    pub fn calculate<'a, I, E, K, C>(
        input: SmoKernelsInput<'a, I, E, K, C>,
    ) -> Option<SmoKernelsOutput>
    where
        I: Eq + Ord + Hash + Copy,
        E: 'a + NonlinearExample,
        K: 'a + Kernel<E>,
        C: 'a + Cache<Identifier = I>,
    {
        let SmoKernelsInput {
            identifiers,
            examples,
            kernel,
            cache,
        } = input;
        let ii = cache.get_or_insert((identifiers.0, identifiers.0), || {
            kernel.eval(examples.0, examples.0)
        });
        let ij = cache.get_or_insert((identifiers.0, identifiers.1), || {
            kernel.eval(examples.0, examples.1)
        });
        let jj = cache.get_or_insert((identifiers.1, identifiers.1), || {
            kernel.eval(examples.1, examples.1)
        });
        let eta = (2.0 * ij) - (ii + jj);
        if eta >= 0.0 {
            return None;
        }
        Some(SmoKernelsOutput { eta, ii, ij, jj })
    }
}
