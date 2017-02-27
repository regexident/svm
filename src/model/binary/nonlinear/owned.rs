// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Non-linear binary model used for persistence.

use std::fmt;
use std::iter::FromIterator;
use std::slice::Iter as VecIter;
use std::vec::IntoIter as VecIntoIter;

use example::nonlinear::Trait as ExampleTrait;
use identifier::Trait as IdentifierTrait;
use kernel::Trait as KernelTrait;
use label::binary::Trait as LabelTrait;
use model::binary::nonlinear::Trait as NonlinearModelTrait;
use model::binary::Trait as ModelTrait;
use problem::binary::Trait as ProblemTrait;

use model::binary::nonlinear::borrowed::Model as BorrowedModel;

/// Non-linear binary model used for persistence.
pub struct Model<L, E, K>
    where L: LabelTrait,
          E: ExampleTrait,
          K: KernelTrait<E>
{
    labels: (L, L),
    kernel: K,
    bias: f64,
    supports: Vec<(E, f64)>,
}

impl<L, E, K> Model<L, E, K>
    where L: LabelTrait,
          E: ExampleTrait,
          K: KernelTrait<E>
{
    #[cfg_attr(feature="inline_it", inline)]
    pub fn new<S>(labels: (L, L), kernel: K, bias: f64, supports: S) -> Self
        where S: Iterator<Item = (E, f64)>
    {
        Model {
            labels: labels,
            kernel: kernel,
            bias: bias,
            supports: Vec::from_iter(supports),
        }
    }

    #[cfg_attr(feature="inline_it", inline)]
    pub fn default(labels: (L, L), kernel: K) -> Self {
        Model {
            labels: labels,
            kernel: kernel,
            bias: 0.0,
            supports: Vec::new(),
        }
    }
}

impl<'a, P, K> From<BorrowedModel<'a, P, K>> for Model<P::Label, P::Example, K>
    where P: 'a + ProblemTrait,
          P::Label: LabelTrait,
          P::Example: ExampleTrait,
          P::Identifier: IdentifierTrait,
          K: KernelTrait<P::Example>
{
    fn from(borrowed: BorrowedModel<'a, P, K>) -> Self {
        let labels = borrowed.labels().clone();
        let kernel = borrowed.kernel().clone();
        let bias = borrowed.bias();
        let alphas = borrowed.into_iter();
        Self::new(labels, kernel, bias, alphas)
    }
}

impl<L, E, K> ModelTrait for Model<L, E, K>
    where L: LabelTrait,
          E: ExampleTrait,
          K: KernelTrait<E>
{
    type Label = L;
    type Example = E;

    fn labels(&self) -> &(Self::Label, Self::Label) {
        &self.labels
    }

    #[cfg_attr(feature="inline_it", inline)]
    fn margin(&self, example: &E) -> f64 {
        let &Model { ref kernel, bias, ref supports, .. } = self;
        supports.iter().fold(bias, |sum, &(ref support, ref alpha)| {
            sum + alpha * kernel.eval(example, support)
        })
    }
}

impl<L, E, K> NonlinearModelTrait for Model<L, E, K>
    where L: LabelTrait,
          E: ExampleTrait,
          K: KernelTrait<E>
{
    type Kernel = K;

    #[cfg_attr(feature="inline_it", inline)]
    fn kernel(&self) -> &Self::Kernel {
        &self.kernel
    }

    #[cfg_attr(feature="inline_it", inline)]
    fn bias(&self) -> f64 {
        self.bias
    }
}

impl<'a, L, E, K> IntoIterator for Model<L, E, K>
    where L: LabelTrait,
          E: ExampleTrait,
          K: KernelTrait<E>
{
    type Item = (E, f64);
    type IntoIter = IntoIter<E>;

    #[cfg_attr(feature="inline_it", inline)]
    fn into_iter(self) -> Self::IntoIter {
        IntoIter { inner: self.supports.into_iter() }
    }
}

impl<'a, L, E, K> IntoIterator for &'a Model<L, E, K>
    where L: LabelTrait,
          E: ExampleTrait,
          K: KernelTrait<E>
{
    type Item = (&'a E, f64);
    type IntoIter = Iter<'a, E>;

    #[cfg_attr(feature="inline_it", inline)]
    fn into_iter(self) -> Self::IntoIter {
        Iter { inner: self.supports.iter() }
    }
}

impl<L, E, K> fmt::Debug for Model<L, E, K>
    where L: LabelTrait + fmt::Debug,
          E: ExampleTrait + fmt::Debug,
          K: KernelTrait<E> + fmt::Debug
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let _ = write!(f, "{{ ");
        let _ = write!(f, "kernel: {:?}, ", self.kernel);
        let _ = write!(f, "bias: {}, ", self.bias);
        let _ = write!(f, "supports: {}", self.supports.len());
        let _ = write!(f, " }}");
        Ok(())
    }
}

pub struct Iter<'a, E>
    where E: 'a + ExampleTrait
{
    inner: VecIter<'a, (E, f64)>,
}

impl<'a, E> Iterator for Iter<'a, E>
    where E: 'a + ExampleTrait
{
    type Item = (&'a E, f64);

    #[cfg_attr(feature="inline_it", inline)]
    fn next(&mut self) -> Option<Self::Item> {
        if let Some(&(ref example, ref alpha)) = self.inner.next() {
            Some((example, *alpha))
        } else {
            None
        }
    }
}

pub struct IntoIter<E>
    where E: ExampleTrait
{
    inner: VecIntoIter<(E, f64)>,
}

impl<E> Iterator for IntoIter<E>
    where E: ExampleTrait
{
    type Item = (E, f64);

    #[cfg_attr(feature="inline_it", inline)]
    fn next(&mut self) -> Option<Self::Item> {
        self.inner.next()
    }
}
