// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

use cache::Trait as CacheTrait;
use kernel::Trait as KernelTrait;
use example::nonlinear::Trait as ExampleTrait;
use identifier::Trait as IdentifierTrait;

pub struct Input<'a, I, E, K, C>
    where I: 'a + IdentifierTrait,
          E: 'a + ExampleTrait,
          K: 'a + KernelTrait<E>,
          C: 'a + CacheTrait<Identifier = I>
{
    pub identifiers: &'a (I, I),
    pub examples: (&'a E, &'a E),
    pub kernel: &'a K,
    pub cache: &'a mut C,
}

pub struct Output {
    pub eta: f64,
    pub ii: f64,
    pub ij: f64,
    pub jj: f64,
}

pub struct Kernels;

impl Kernels {
    #[cfg_attr(feature="flame_it", flame)]
    #[cfg_attr(feature="inline_it", inline)]
    pub fn calculate<'a, I, E, K, C>(input: Input<'a, I, E, K, C>) -> Option<Output>
        where I: IdentifierTrait,
              E: 'a + ExampleTrait,
              K: 'a + KernelTrait<E>,
              C: 'a + CacheTrait<Identifier = I>
    {
        let Input {
            identifiers,
            examples,
            kernel,
            cache,
        } = input;
        let ii = cache.get_or_insert((identifiers.0, identifiers.0),
                                     || kernel.eval(examples.0, examples.0));
        let ij = cache.get_or_insert((identifiers.0, identifiers.1),
                                     || kernel.eval(examples.0, examples.1));
        let jj = cache.get_or_insert((identifiers.1, identifiers.1),
                                     || kernel.eval(examples.1, examples.1));
        let eta = (2.0 * ij) - (ii + jj);
        if eta >= 0.0 {
            return None;
        }
        Some(Output {
                 eta: eta,
                 ii: ii,
                 ij: ij,
                 jj: jj,
             })
    }
}
