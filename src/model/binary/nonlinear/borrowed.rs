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
use problem::binary::Trait as ProblemTrait;

use gradient::nonlinear::Gradient;
use label::binary::Label as BinaryLabel;
use lagrange::Pair as LagrangePair;
use model::binary::nonlinear::owned::Model as OwnedModel;

pub struct Model<'a, P, K>
    where P: 'a + ProblemTrait,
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
    where P: 'a + ProblemTrait,
          P::Example: ExampleTrait,
          P::Identifier: IdentifierTrait,
          K: KernelTrait<P::Example>
{
    #[inline]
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

    #[inline]
    pub fn default(problem: &'a P, kernel: K) -> Self {
        Model {
            problem: problem,
            kernel: kernel,
            bias: 0.0,
            alphas: HashMap::new(),
        }
    }

    #[inline]
    pub fn to_owned(&self) -> OwnedModel<P::Example, K> {
        let alphas = self.alphas.iter().map(|(identifier, alpha)| {
            let example = self.problem.example(identifier);
            (example.clone(), *alpha)
        });
        OwnedModel::new(self.kernel.clone(), self.bias, alphas)
    }
}

impl<'a, P, K> ModelTrait for Model<'a, P, K>
    where P: 'a + ProblemTrait,
          P::Example: ExampleTrait,
          P::Identifier: IdentifierTrait,
          K: KernelTrait<P::Example>
{
    type Example = P::Example;

    #[inline]
    fn margin(&self, example: &P::Example) -> f64 {
        self.alphas.iter().fold(self.bias, |sum, (identifier, alpha)| {
            let support = self.problem.example(identifier);
            let label = self.problem.label(identifier);
            sum + alpha * label.sign() * self.kernel.eval(example, support)
        })
    }
}

impl<'a, P, K> NonlinearModelTrait for Model<'a, P, K>
    where P: 'a + ProblemTrait,
          P::Example: ExampleTrait,
          P::Identifier: IdentifierTrait,
          K: KernelTrait<P::Example>
{
    type Kernel = K;

    #[inline]
    fn kernel(&self) -> &Self::Kernel {
        &self.kernel
    }

    #[inline]
    fn bias(&self) -> f64 {
        self.bias
    }
}

impl<'a, P, K> IntoIterator for Model<'a, P, K>
    where P: 'a + ProblemTrait,
          P::Example: ExampleTrait,
          P::Identifier: IdentifierTrait,
          K: KernelTrait<P::Example>
{
    type Item = (P::Example, f64);
    type IntoIter = IntoIter<P::Example>;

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

impl<'a, P, K> IntoIterator for &'a Model<'a, P, K>
    where P: 'a + ProblemTrait,
          P::Example: ExampleTrait,
          P::Identifier: IdentifierTrait,
          K: KernelTrait<P::Example>
{
    type Item = (&'a P::Example, f64);
    type IntoIter = Iter<'a, P>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        Iter {
            problem: self.problem,
            alphas: self.alphas.iter(),
        }
    }
}

impl<'a, P, K> OptimizableLinearModelTrait for Model<'a, P, K>
    where P: 'a + ProblemTrait,
          P::Example: ExampleTrait,
          P::Identifier: IdentifierTrait,
          P::Identifiers: Clone,
          K: KernelTrait<P::Example>
{
    type Identifier = P::Identifier;
    type Identifiers = P::Identifiers;

    #[inline]
    fn update(&mut self, gradient: Gradient<Self::Identifier>) {
        let Gradient { bias, alphas } = gradient;
        self.bias = bias;
        let mut update_lagrange = |(identifier, delta)| {
            let alpha = self.alpha(&identifier);
            let new_alpha = alpha + delta;
            if new_alpha == 0.0 {
                self.alphas.remove(&identifier);
            } else {
                self.alphas.insert(identifier.clone(), new_alpha);
            }
        };
        for LagrangePair { first, second } in alphas {
            update_lagrange(first);
            update_lagrange(second);
        }
    }

    #[inline]
    fn identifiers(&self) -> Self::Identifiers {
        self.problem.identifiers()
    }

    #[inline]
    fn identifiers_for(&self, label: &BinaryLabel) -> Self::Identifiers {
        self.problem.identifiers_for(&label)
    }

    #[inline]
    fn label(&self, identifier: &Self::Identifier) -> BinaryLabel {
        self.problem.label(identifier)
    }

    #[inline]
    fn example(&self, identifier: &Self::Identifier) -> &Self::Example {
        self.problem.example(identifier)
    }

    #[inline]
    fn alpha(&self, identifier: &Self::Identifier) -> f64 {
        self.alphas.get(identifier).map_or(0.0, |a| *a)
    }
}

impl<'a, P, K> fmt::Debug for Model<'a, P, K>
    where P: 'a + ProblemTrait + fmt::Debug,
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
    where P: 'a + ProblemTrait,
          P::Example: ExampleTrait,
          P::Identifier: IdentifierTrait
{
    problem: &'a P,
    alphas: HashMapIter<'a, P::Identifier, f64>,
}

impl<'a, P> Iterator for Iter<'a, P>
    where P: 'a + ProblemTrait,
          P::Example: ExampleTrait,
          P::Identifier: IdentifierTrait
{
    type Item = (&'a P::Example, f64);

    #[inline]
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

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.inner.next()
    }
}
