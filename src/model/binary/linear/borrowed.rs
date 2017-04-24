// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Linear binary model used for optimization.

use std::fmt;

use example::linear::Trait as ExampleTrait;
use identifier::Trait as IdentifierTrait;
use model::binary::linear::optimizable::Trait as OptimizableLinearModelTrait;
use model::binary::linear::Trait as LinearModelTrait;
use model::binary::Trait as ModelTrait;
use problem::Trait as ProblemTrait;
use problem::binary::Trait as BinaryProblemTrait;
use topic::binary::Trait as BinaryTopicTrait;
use topic::Trait as TopicTrait;
use weights::Trait as WeightsTrait;

use gradient::linear::Gradient;

/// Linear binary model used for optimization.
pub struct Model<'a, P>
    where P: 'a + BinaryProblemTrait,
          P::Example: ExampleTrait
{
    problem: &'a P,
    bias: f64,
    weights: <P::Example as ExampleTrait>::Weights,
}

impl<'a, P> Model<'a, P>
    where P: 'a + BinaryProblemTrait,
          P::Example: ExampleTrait
{
    #[cfg_attr(feature="inline_it", inline)]
    pub fn new(problem: &'a P, bias: f64, weights: <P::Example as ExampleTrait>::Weights) -> Self {
        Model {
            problem: problem,
            bias: bias,
            weights: weights,
        }
    }

    #[cfg_attr(feature="inline_it", inline)]
    pub fn default(problem: &'a P) -> Self {
        Model {
            problem: problem,
            bias: 0.0,
            weights: <P::Example as ExampleTrait>::Weights::default(),
        }
    }
}

impl<'a, P> TopicTrait for Model<'a, P>
    where P: 'a + BinaryProblemTrait,
          P::Example: ExampleTrait
{
    type Label = P::Label;
    type Example = P::Example;
}

impl<'a, P> BinaryTopicTrait for Model<'a, P>
    where P: 'a + BinaryProblemTrait,
          P::Example: ExampleTrait
{
    #[cfg_attr(feature="flame_it", flame)]
    #[cfg_attr(feature="inline_it", inline)]
    fn labels(&self) -> (&Self::Label, &Self::Label) {
        self.problem.labels()
    }
}

impl<'a, P> ProblemTrait for Model<'a, P>
    where P: 'a + BinaryProblemTrait,
          P::Example: ExampleTrait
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

impl<'a, P> BinaryProblemTrait for Model<'a, P>
    where P: 'a + BinaryProblemTrait,
          P::Example: ExampleTrait
{
}

impl<'a, P> ModelTrait for Model<'a, P>
    where P: 'a + BinaryProblemTrait,
          P::Example: ExampleTrait
{
    #[cfg_attr(feature="flame_it", flame)]
    #[cfg_attr(feature="inline_it", inline)]
    fn margin(&self, example: &P::Example) -> f64 {
        self.bias + self.weights.dot_product(example)
    }
}

impl<'a, P> LinearModelTrait for Model<'a, P>
    where P: 'a + BinaryProblemTrait,
          P::Example: ExampleTrait
{
    #[cfg_attr(feature="inline_it", inline)]
    fn bias(&self) -> f64 {
        self.bias
    }

    #[cfg_attr(feature="inline_it", inline)]
    fn weights(&self) -> &<P::Example as ExampleTrait>::Weights {
        &self.weights
    }
}

impl<'a, P> OptimizableLinearModelTrait for Model<'a, P>
    where P: 'a + BinaryProblemTrait,
          P::Example: ExampleTrait,
          P::Identifier: IdentifierTrait,
          P::Identifiers: Clone
{
    #[cfg_attr(feature="flame_it", flame)]
    #[cfg_attr(feature="inline_it", inline)]
    fn update(&mut self, gradient: Gradient<Self::Example>) {
        let Gradient { bias, weights } = gradient;
        self.bias += bias;
        self.weights.apply_gradient(&weights);
    }
}

impl<'a, P> fmt::Debug for Model<'a, P>
    where P: 'a + BinaryProblemTrait,
          P::Example: ExampleTrait,
          <P::Example as ExampleTrait>::Weights: fmt::Debug
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let _ = write!(f, "{{ ");
        let _ = write!(f, "bias: {}, ", self.bias);
        let _ = write!(f, "weights: {:?}", self.weights);
        let _ = write!(f, " }}");
        Ok(())
    }
}

#[cfg(test)]
mod test {
    use expectest::prelude::*;

    use std::iter::FromIterator;

    use model::binary::linear::Trait as LinearModelTrait;

    use label::binary::Label;
    use model::binary::linear::borrowed::Model as BorrowedModel;
    use problem::binary::owned::Problem as OwnedProblem;
    use vectors::DenseVector;

    type Example = DenseVector<f64>;
    type Problem = OwnedProblem<Label, Example>;

    #[test]
    fn new() {
        let problem: Problem = OwnedProblem::new((Label::Positive, vec![]),
                                                 (Label::Negative, vec![]));
        let bias = 42.0;
        let weights = dense_vec![0.1, 0.2, 0.3];
        let subject = BorrowedModel::new(&problem, bias, weights.clone());
        expect!(subject.bias).to(be_equal_to(bias));
        expect!(subject.weights).to(be_equal_to(weights));
    }

    #[test]
    fn default() {
        let problem: Problem = OwnedProblem::new((Label::Positive, vec![]),
                                                 (Label::Negative, vec![]));
        let subject = BorrowedModel::default(&problem);
        expect!(subject.bias).to(be_equal_to(0.0));
        expect!(subject.weights).to(be_equal_to(dense_vec![]));
    }

    #[test]
    fn bias() {
        let problem: Problem = OwnedProblem::new((Label::Positive, vec![]),
                                                 (Label::Negative, vec![]));
        let subject = BorrowedModel::default(&problem);
        expect!(subject.bias()).to(be_equal_to(0.0));
    }

    #[test]
    fn weights() {
        let problem: Problem = OwnedProblem::new((Label::Positive, vec![]),
                                                 (Label::Negative, vec![]));
        let subject = BorrowedModel::default(&problem);
        expect!(subject.weights()).to(be_equal_to(&dense_vec![]));
    }
}
