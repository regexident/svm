// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Non-linear binary model used for persistence.

use std::fmt;
use std::hash::Hash;
use std::iter::FromIterator;
use std::slice::Iter as VecIter;
use std::vec::IntoIter as VecIntoIter;

use crate::example::nonlinear::NonlinearExample;
use crate::kernel::Kernel;
use crate::label::binary::BinaryLabel;
use crate::model::binary::BinaryModel;
use crate::model::binary::nonlinear::NonlinearBinaryModel;
use crate::problem::binary::BinaryProblem;
use crate::topic::Topic;
use crate::topic::binary::BinaryTopic;

use crate::model::binary::nonlinear::borrowed::BorrowedNonlinearBinaryModel as BorrowedModel;

/// Non-linear binary model used for persistence.
pub struct OwnedNonlinearBinaryModel<L, E, K>
where
    L: BinaryLabel,
    E: NonlinearExample,
    K: Kernel<E>,
{
    labels: (L, L),
    kernel: K,
    bias: f64,
    supports: Vec<(E, f64)>,
}

impl<L, E, K> OwnedNonlinearBinaryModel<L, E, K>
where
    L: BinaryLabel,
    E: NonlinearExample,
    K: Kernel<E>,
{
    pub fn new<S>(labels: (L, L), kernel: K, bias: f64, supports: S) -> Self
    where
        S: Iterator<Item = (E, f64)>,
    {
        OwnedNonlinearBinaryModel {
            labels,
            kernel,
            bias,
            supports: Vec::from_iter(supports),
        }
    }

    pub fn default(labels: (L, L), kernel: K) -> Self {
        OwnedNonlinearBinaryModel {
            labels,
            kernel,
            bias: 0.0,
            supports: Vec::new(),
        }
    }
}

impl<'a, P, K> From<BorrowedModel<'a, P, K>> for OwnedNonlinearBinaryModel<P::Label, P::Example, K>
where
    P: 'a + BinaryProblem,
    P::Label: BinaryLabel,
    P::Example: NonlinearExample,
    P::Identifier: Eq + Ord + Hash + Copy,
    K: Kernel<P::Example>,
{
    fn from(borrowed: BorrowedModel<'a, P, K>) -> Self {
        let labels = {
            let (lhs_label, rhs_label) = borrowed.labels();
            (lhs_label.clone(), rhs_label.clone())
        };
        let kernel = borrowed.kernel().clone();
        let bias = borrowed.bias();
        let alphas = borrowed.into_iter();
        Self::new(labels, kernel, bias, alphas)
    }
}

impl<L, E, K> Topic for OwnedNonlinearBinaryModel<L, E, K>
where
    L: BinaryLabel,
    E: NonlinearExample,
    K: Kernel<E>,
{
    type Label = L;
    type Example = E;
}

impl<L, E, K> BinaryTopic for OwnedNonlinearBinaryModel<L, E, K>
where
    L: BinaryLabel,
    E: NonlinearExample,
    K: Kernel<E>,
{
    fn labels(&self) -> (&Self::Label, &Self::Label) {
        (&self.labels.0, &self.labels.1)
    }
}

impl<L, E, K> BinaryModel for OwnedNonlinearBinaryModel<L, E, K>
where
    L: BinaryLabel,
    E: NonlinearExample,
    K: Kernel<E>,
{
    fn margin(&self, example: &E) -> f64 {
        let supports = self.supports.iter().map(|(e, a)| (e, *a));
        crate::model::binary::nonlinear::margin_from_supports(
            &self.kernel,
            self.bias,
            example,
            supports,
        )
    }
}

impl<L, E, K> IntoIterator for OwnedNonlinearBinaryModel<L, E, K>
where
    L: BinaryLabel,
    E: NonlinearExample,
    K: Kernel<E>,
{
    type Item = (E, f64);
    type IntoIter = OwnedNonlinearBinaryModelIntoIter<E>;

    fn into_iter(self) -> Self::IntoIter {
        OwnedNonlinearBinaryModelIntoIter {
            inner: self.supports.into_iter(),
        }
    }
}

impl<'a, L, E, K> IntoIterator for &'a OwnedNonlinearBinaryModel<L, E, K>
where
    L: BinaryLabel,
    E: NonlinearExample,
    K: Kernel<E>,
{
    type Item = (&'a E, f64);
    type IntoIter = OwnedNonlinearBinaryModelIter<'a, E>;

    fn into_iter(self) -> Self::IntoIter {
        OwnedNonlinearBinaryModelIter {
            inner: self.supports.iter(),
        }
    }
}

impl<L, E, K> fmt::Debug for OwnedNonlinearBinaryModel<L, E, K>
where
    L: BinaryLabel + fmt::Debug,
    E: NonlinearExample + fmt::Debug,
    K: Kernel<E> + fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{{ ")?;
        write!(f, "kernel: {:?}, ", self.kernel)?;
        write!(f, "bias: {}, ", self.bias)?;
        write!(f, "supports: {}", self.supports.len())?;
        write!(f, " }}")
    }
}

pub struct OwnedNonlinearBinaryModelIter<'a, E>
where
    E: 'a + NonlinearExample,
{
    inner: VecIter<'a, (E, f64)>,
}

impl<'a, E> Iterator for OwnedNonlinearBinaryModelIter<'a, E>
where
    E: 'a + NonlinearExample,
{
    type Item = (&'a E, f64);

    fn next(&mut self) -> Option<Self::Item> {
        if let Some((example, alpha)) = self.inner.next() {
            Some((example, *alpha))
        } else {
            None
        }
    }
}

pub struct OwnedNonlinearBinaryModelIntoIter<E>
where
    E: NonlinearExample,
{
    inner: VecIntoIter<(E, f64)>,
}

impl<E> Iterator for OwnedNonlinearBinaryModelIntoIter<E>
where
    E: NonlinearExample,
{
    type Item = (E, f64);

    fn next(&mut self) -> Option<Self::Item> {
        self.inner.next()
    }
}
