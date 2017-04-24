// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Non-linear binary model used for optimization.

use std::collections::hash_map::Iter as HashMapIter;
use std::collections::HashMap;
use std::fmt;
use std::iter::FromIterator;
use std::vec::IntoIter as VecIntoIter;

use example::nonlinear::Trait as ExampleTrait;
use identifier::Trait as IdentifierTrait;
use kernel::Trait as KernelTrait;
use model::binary::nonlinear::optimizable::Trait as OptimizableLinearModelTrait;
use model::binary::nonlinear::Trait as NonlinearModelTrait;
use model::binary::Trait as ModelTrait;
use problem::Trait as ProblemTrait;
use problem::binary::Trait as BinaryProblemTrait;
use topic::binary::Trait as BinaryTopicTrait;
use topic::Trait as TopicTrait;

use gradient::nonlinear::Gradient;
use lagrange::Multiplier as LagrangeMultiplier;

/// Non-linear binary model used for optimization.
pub struct Model<'a, P, K>
    where P: 'a + BinaryProblemTrait,
          P::Example: ExampleTrait,
          P::Identifier: IdentifierTrait,
          K: 'a + KernelTrait<P::Example>
{
    problem: &'a P,
    kernel: K,
    bias: f64,
    alphas: HashMap<P::Identifier, f64>,
}

impl<'a, P, K> Model<'a, P, K>
    where P: 'a + BinaryProblemTrait,
          P::Example: ExampleTrait,
          P::Identifier: IdentifierTrait,
          K: KernelTrait<P::Example>
{
    #[cfg_attr(feature="inline_it", inline)]
    pub fn new<I>(problem: &'a P, kernel: K, bias: f64, alphas: I) -> Self
        where I: Iterator<Item = (P::Identifier, (P::Example, f64))>
    {
        Model {
            problem: problem,
            kernel: kernel,
            bias: bias,
            alphas: HashMap::from_iter(alphas.map(|(i, (_, a))| (i, a))),
        }
    }

    #[cfg_attr(feature="inline_it", inline)]
    pub fn default(problem: &'a P, kernel: K) -> Self {
        Model {
            problem: problem,
            kernel: kernel,
            bias: 0.0,
            alphas: HashMap::new(),
        }
    }

    #[cfg_attr(feature="inline_it", inline)]
    pub fn iter(&'a self) -> Iter<'a, P> {
        Iter {
            problem: self.problem,
            alphas: self.alphas.iter(),
        }
    }
}

impl<'a, P, K> TopicTrait for Model<'a, P, K>
    where P: 'a + BinaryProblemTrait,
          P::Example: ExampleTrait,
          P::Identifier: IdentifierTrait,
          K: KernelTrait<P::Example>
{
    type Label = P::Label;
    type Example = P::Example;
}

impl<'a, P, K> BinaryTopicTrait for Model<'a, P, K>
    where P: 'a + BinaryProblemTrait,
          P::Example: ExampleTrait,
          P::Identifier: IdentifierTrait,
          K: KernelTrait<P::Example>
{
    #[cfg_attr(feature="flame_it", flame)]
    #[cfg_attr(feature="inline_it", inline)]
    fn labels(&self) -> (&Self::Label, &Self::Label) {
        self.problem.labels()
    }
}

impl<'a, P, K> ProblemTrait for Model<'a, P, K>
    where P: 'a + BinaryProblemTrait,
          P::Example: ExampleTrait,
          P::Identifier: IdentifierTrait,
          K: KernelTrait<P::Example>
{
    type Identifier = P::Identifier;
    type Identifiers = P::Identifiers;
    type Sampler = P::Sampler;

    #[cfg_attr(feature="inline_it", inline)]
    fn identifiers(&self, label: &Self::Label) -> Self::Identifiers {
        self.problem.identifiers(label)
    }

    #[cfg_attr(feature="inline_it", inline)]
    fn label(&self, identifier: &Self::Identifier) -> &Self::Label {
        self.problem.label(identifier)
    }

    #[cfg_attr(feature="inline_it", inline)]
    fn example(&self, identifier: &Self::Identifier) -> &Self::Example {
        self.problem.example(identifier)
    }

    #[cfg_attr(feature="flame_it", flame)]
    #[cfg_attr(feature="inline_it", inline)]
    fn sampler(&self, label: &Self::Label) -> Self::Sampler {
        self.problem.sampler(label)
    }
}

impl<'a, P, K> BinaryProblemTrait for Model<'a, P, K>
    where P: 'a + BinaryProblemTrait,
          P::Example: ExampleTrait,
          P::Identifier: IdentifierTrait,
          K: KernelTrait<P::Example>
{
}

impl<'a, P, K> ModelTrait for Model<'a, P, K>
    where P: 'a + BinaryProblemTrait,
          P::Example: ExampleTrait,
          P::Identifier: IdentifierTrait,
          K: KernelTrait<P::Example>
{
    #[cfg_attr(feature="inline_it", inline)]
    fn margin(&self, example: &P::Example) -> f64 {
        self.alphas
            .iter()
            .fold(self.bias, |sum, (identifier, alpha)| {
                let support = self.problem.example(identifier);
                let label = self.problem.label(identifier);
                let sign = self.sign(label);
                sum + alpha * sign * self.kernel.eval(example, support)
            })
    }
}

impl<'a, P, K> NonlinearModelTrait for Model<'a, P, K>
    where P: 'a + BinaryProblemTrait,
          P::Example: ExampleTrait,
          P::Identifier: IdentifierTrait,
          K: KernelTrait<P::Example>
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

    #[cfg_attr(feature="inline_it", inline)]
    fn alpha(&self, identifier: &Self::Identifier) -> f64 {
        self.alphas.get(identifier).map_or(0.0, |a| *a)
    }
}

impl<'a, P, K> IntoIterator for Model<'a, P, K>
    where P: 'a + BinaryProblemTrait,
          P::Example: ExampleTrait,
          P::Identifier: IdentifierTrait,
          K: KernelTrait<P::Example>
{
    type Item = (P::Example, f64);
    type IntoIter = IntoIter<P::Example>;

    #[cfg_attr(feature="inline_it", inline)]
    fn into_iter(self) -> Self::IntoIter {
        let supports: Vec<_> = self.alphas
            .iter()
            .map(|(identifier, alpha)| {
                     let example = self.problem.example(identifier);
                     (example.clone(), *alpha)
                 })
            .collect();
        IntoIter { inner: supports.into_iter() }
    }
}

impl<'a, P, K> OptimizableLinearModelTrait for Model<'a, P, K>
    where P: 'a + BinaryProblemTrait,
          P::Example: ExampleTrait,
          P::Identifier: IdentifierTrait,
          P::Identifiers: Clone,
          K: KernelTrait<P::Example>
{
    #[cfg_attr(feature="inline_it", inline)]
    fn update(&mut self, gradient: Gradient<Self::Identifier>) {
        let Gradient { bias, alphas } = gradient;
        self.bias += bias;
        for LagrangeMultiplier { identifier, alpha } in alphas {
            let new_alpha = self.alpha(&identifier) + alpha;
            if new_alpha == 0.0 {
                self.alphas.remove(&identifier);
            } else {
                self.alphas.insert(identifier, new_alpha);
            }
        }
    }
}

impl<'a, P, K> fmt::Debug for Model<'a, P, K>
    where P: 'a + BinaryProblemTrait + fmt::Debug,
          P::Example: ExampleTrait,
          P::Identifier: IdentifierTrait + fmt::Debug,
          K: KernelTrait<P::Example> + fmt::Debug
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let alphas: Vec<_> = self.alphas
            .iter()
            .map(|(identifier, alpha)| format!("{:?}: {:?}", identifier, alpha))
            .collect();
        let _ = write!(f, "{{ ");
        let _ = write!(f, "problem: {:?}, ", self.problem);
        let _ = write!(f, "kernel: {:?}, ", self.kernel);
        let _ = write!(f, "bias: {}, ", self.bias);
        let _ = write!(f, "alphas: {}", alphas.join(", "));
        let _ = write!(f, " }}");
        Ok(())
    }
}

pub struct Iter<'a, P>
    where P: 'a + BinaryProblemTrait,
          P::Example: ExampleTrait,
          P::Identifier: IdentifierTrait
{
    problem: &'a P,
    alphas: HashMapIter<'a, P::Identifier, f64>,
}

impl<'a, P> Iterator for Iter<'a, P>
    where P: 'a + BinaryProblemTrait,
          P::Example: ExampleTrait,
          P::Identifier: IdentifierTrait
{
    type Item = (&'a P::Example, f64);

    #[cfg_attr(feature="inline_it", inline)]
    fn next(&mut self) -> Option<Self::Item> {
        if let Some((identifier, alpha)) = self.alphas.next() {
            let example = self.problem.example(identifier);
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
