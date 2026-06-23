// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Non-linear binary model used for optimization.

use std::collections::HashMap;
use std::collections::hash_map::Iter as HashMapIter;
use std::fmt;
use std::hash::Hash;
use std::iter::FromIterator;
use std::vec::IntoIter as VecIntoIter;

use crate::example::nonlinear::NonlinearExample;
use crate::kernel::Kernel;
use crate::model::binary::BinaryModel;
use crate::model::binary::nonlinear::NonlinearBinaryModel;
use crate::model::binary::nonlinear::optimizable::OptimizableModel;
use crate::problem::Problem;
use crate::problem::binary::BinaryProblem;
use crate::topic::Topic;
use crate::topic::binary::BinaryTopic;

use crate::gradient::nonlinear::NonlinearGradient;

/// Non-linear binary model used for optimization.
pub struct BorrowedNonlinearBinaryModel<'a, P, K>
where
    P: 'a + BinaryProblem,
    P::Example: NonlinearExample,
    P::Identifier: Eq + Ord + Hash + Copy,
    K: 'a + Kernel<P::Example>,
{
    pub(crate) problem: &'a P,
    kernel: K,
    bias: f64,
    pub(crate) alphas: HashMap<P::Identifier, f64>,
}

impl<'a, P, K> BorrowedNonlinearBinaryModel<'a, P, K>
where
    P: 'a + BinaryProblem,
    P::Example: NonlinearExample,
    P::Identifier: Eq + Ord + Hash + Copy,
    K: Kernel<P::Example>,
{
    pub fn new<I>(problem: &'a P, kernel: K, bias: f64, alphas: I) -> Self
    where
        I: Iterator<Item = (P::Identifier, (P::Example, f64))>,
    {
        BorrowedNonlinearBinaryModel {
            problem,
            kernel,
            bias,
            alphas: HashMap::from_iter(alphas.map(|(i, (_, a))| (i, a))),
        }
    }

    pub fn default(problem: &'a P, kernel: K) -> Self {
        BorrowedNonlinearBinaryModel {
            problem,
            kernel,
            bias: 0.0,
            alphas: HashMap::new(),
        }
    }

    pub fn iter(&'a self) -> BorrowedNonlinearBinaryModelIter<'a, P> {
        BorrowedNonlinearBinaryModelIter {
            problem: self.problem,
            alphas: self.alphas.iter(),
        }
    }
}

impl<'a, P, K> Topic for BorrowedNonlinearBinaryModel<'a, P, K>
where
    P: 'a + BinaryProblem,
    P::Example: NonlinearExample,
    P::Identifier: Eq + Ord + Hash + Copy,
    K: Kernel<P::Example>,
{
    type Label = P::Label;
    type Example = P::Example;
}

impl<'a, P, K> BinaryTopic for BorrowedNonlinearBinaryModel<'a, P, K>
where
    P: 'a + BinaryProblem,
    P::Example: NonlinearExample,
    P::Identifier: Eq + Ord + Hash + Copy,
    K: Kernel<P::Example>,
{
    fn labels(&self) -> (&Self::Label, &Self::Label) {
        self.problem.labels()
    }
}

impl<'a, P, K> Problem for BorrowedNonlinearBinaryModel<'a, P, K>
where
    P: 'a + BinaryProblem,
    P::Example: NonlinearExample,
    P::Identifier: Eq + Ord + Hash + Copy,
    K: Kernel<P::Example>,
{
    type Identifier = P::Identifier;
    type Identifiers = P::Identifiers;
    type Sampler = P::Sampler;

    fn identifiers(&self, label: &Self::Label) -> Option<Self::Identifiers> {
        self.problem.identifiers(label)
    }

    fn label(&self, identifier: &Self::Identifier) -> Option<&Self::Label> {
        self.problem.label(identifier)
    }

    fn example(&self, identifier: &Self::Identifier) -> Option<&Self::Example> {
        self.problem.example(identifier)
    }

    fn sampler(&self, label: &Self::Label) -> Option<Self::Sampler> {
        self.problem.sampler(label)
    }
}

impl<'a, P, K> BinaryProblem for BorrowedNonlinearBinaryModel<'a, P, K>
where
    P: 'a + BinaryProblem,
    P::Example: NonlinearExample,
    P::Identifier: Eq + Ord + Hash + Copy,
    K: Kernel<P::Example>,
{
}

impl<'a, P, K> BinaryModel for BorrowedNonlinearBinaryModel<'a, P, K>
where
    P: 'a + BinaryProblem,
    P::Example: NonlinearExample,
    P::Identifier: Eq + Ord + Hash + Copy,
    K: Kernel<P::Example>,
{
    fn margin(&self, example: &P::Example) -> f64 {
        let supports = self.alphas.iter().map(|(identifier, alpha)| {
            let support = self
                .problem
                .example(identifier)
                .expect("identifier is a valid support vector from the internal map");
            let label = self
                .problem
                .label(identifier)
                .expect("identifier is a valid support vector from the internal map");
            let sign = self.sign(label);
            (support, alpha * sign)
        });
        crate::model::binary::nonlinear::margin_from_supports(
            &self.kernel,
            self.bias,
            example,
            supports,
        )
    }
}

impl<'a, P, K> NonlinearBinaryModel for BorrowedNonlinearBinaryModel<'a, P, K>
where
    P: 'a + BinaryProblem,
    P::Example: NonlinearExample,
    P::Identifier: Eq + Ord + Hash + Copy,
    K: Kernel<P::Example>,
{
    type Kernel = K;

    fn kernel(&self) -> &Self::Kernel {
        &self.kernel
    }

    fn bias(&self) -> f64 {
        self.bias
    }

    fn alpha(&self, identifier: &Self::Identifier) -> f64 {
        self.alphas.get(identifier).map_or(0.0, |a| *a)
    }
}

impl<'a, P, K> IntoIterator for BorrowedNonlinearBinaryModel<'a, P, K>
where
    P: 'a + BinaryProblem,
    P::Example: NonlinearExample,
    P::Identifier: Eq + Ord + Hash + Copy,
    K: Kernel<P::Example>,
{
    type Item = (P::Example, f64);
    type IntoIter = BorrowedNonlinearBinaryModelIntoIter<P::Example>;

    fn into_iter(self) -> Self::IntoIter {
        let supports: Vec<_> = self
            .alphas
            .iter()
            .map(|(identifier, alpha)| {
                let label = self
                    .problem
                    .label(identifier)
                    .expect("identifier is a valid support vector from the internal map");
                let sign = if self.sign(label) > 0.0 { 1.0 } else { -1.0 };
                let example = self
                    .problem
                    .example(identifier)
                    .expect("identifier is a valid support vector from the internal map");
                (example.clone(), alpha * sign)
            })
            .collect();
        BorrowedNonlinearBinaryModelIntoIter {
            inner: supports.into_iter(),
        }
    }
}

impl<'a, P, K> OptimizableModel for BorrowedNonlinearBinaryModel<'a, P, K>
where
    P: 'a + BinaryProblem,
    P::Example: NonlinearExample,
    P::Identifier: Eq + Ord + Hash + Copy,
    P::Identifiers: Clone,
    K: Kernel<P::Example>,
{
    fn update(&mut self, gradient: NonlinearGradient<Self::Identifier>) {
        self.bias += gradient.bias();
        for multiplier in gradient.alphas() {
            let new_alpha = self.alpha(multiplier.identifier()) + multiplier.alpha();
            if new_alpha == 0.0 {
                self.alphas.remove(multiplier.identifier());
            } else {
                self.alphas.insert(*multiplier.identifier(), new_alpha);
            }
        }
    }
}

impl<'a, P, K> fmt::Debug for BorrowedNonlinearBinaryModel<'a, P, K>
where
    P: 'a + BinaryProblem + fmt::Debug,
    P::Example: NonlinearExample,
    P::Identifier: Eq + Ord + Hash + Copy + fmt::Debug,
    K: Kernel<P::Example> + fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let alphas: Vec<_> = self
            .alphas
            .iter()
            .map(|(identifier, alpha)| format!("{:?}: {:?}", identifier, alpha))
            .collect();
        write!(f, "{{ ")?;
        write!(f, "problem: {:?}, ", self.problem)?;
        write!(f, "kernel: {:?}, ", self.kernel)?;
        write!(f, "bias: {}, ", self.bias)?;
        write!(f, "alphas: {}", alphas.join(", "))?;
        write!(f, " }}")
    }
}

pub struct BorrowedNonlinearBinaryModelIter<'a, P>
where
    P: 'a + BinaryProblem,
    P::Example: NonlinearExample,
    P::Identifier: Eq + Ord + Hash + Copy,
{
    problem: &'a P,
    alphas: HashMapIter<'a, P::Identifier, f64>,
}

impl<'a, P> Iterator for BorrowedNonlinearBinaryModelIter<'a, P>
where
    P: 'a + BinaryProblem,
    P::Example: NonlinearExample,
    P::Identifier: Eq + Ord + Hash + Copy,
{
    type Item = (&'a P::Example, f64);

    fn next(&mut self) -> Option<Self::Item> {
        if let Some((identifier, alpha)) = self.alphas.next() {
            let example = self
                .problem
                .example(identifier)
                .expect("identifier is a valid support vector from the internal map");
            Some((example, *alpha))
        } else {
            None
        }
    }
}

pub struct BorrowedNonlinearBinaryModelIntoIter<E>
where
    E: NonlinearExample,
{
    inner: VecIntoIter<(E, f64)>,
}

impl<E> Iterator for BorrowedNonlinearBinaryModelIntoIter<E>
where
    E: NonlinearExample,
{
    type Item = (E, f64);

    fn next(&mut self) -> Option<Self::Item> {
        self.inner.next()
    }
}
