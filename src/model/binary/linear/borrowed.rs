// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Linear binary model used for optimization.

use std::hash::Hash;
use std::fmt;

use crate::example::linear::LinearExample;
use crate::model::binary::linear::optimizable::OptimizableLinearModel;
use crate::model::binary::linear::LinearBinaryModel;
use crate::model::binary::BinaryModel;
use crate::problem::binary::BinaryProblem;
use crate::problem::Problem;
use crate::topic::binary::BinaryTopic;
use crate::topic::Topic;
use crate::weights::Weights;

use crate::gradient::linear::Gradient;

/// Linear binary model used for optimization.
pub struct Model<'a, P>
where
    P: 'a + BinaryProblem,
    P::Example: LinearExample,
{
    problem: &'a P,
    bias: f64,
    weights: <P::Example as LinearExample>::Weights,
}

impl<'a, P> Model<'a, P>
where
    P: 'a + BinaryProblem,
    P::Example: LinearExample,
{
    pub fn new(problem: &'a P, bias: f64, weights: <P::Example as LinearExample>::Weights) -> Self {
        Model {
            problem: problem,
            bias: bias,
            weights: weights,
        }
    }

    pub fn default(problem: &'a P) -> Self {
        Model {
            problem: problem,
            bias: 0.0,
            weights: <P::Example as LinearExample>::Weights::default(),
        }
    }
}

impl<'a, P> Topic for Model<'a, P>
where
    P: 'a + BinaryProblem,
    P::Example: LinearExample,
{
    type Label = P::Label;
    type Example = P::Example;
}

impl<'a, P> BinaryTopic for Model<'a, P>
where
    P: 'a + BinaryProblem,
    P::Example: LinearExample,
{
    fn labels(&self) -> (&Self::Label, &Self::Label) {
        self.problem.labels()
    }
}

impl<'a, P> Problem for Model<'a, P>
where
    P: 'a + BinaryProblem,
    P::Example: LinearExample,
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

impl<'a, P> BinaryProblem for Model<'a, P>
where
    P: 'a + BinaryProblem,
    P::Example: LinearExample,
{
}

impl<'a, P> BinaryModel for Model<'a, P>
where
    P: 'a + BinaryProblem,
    P::Example: LinearExample<Scalar = f64>,
{
    fn margin(&self, example: &P::Example) -> f64 {
        self.bias + self.weights.dot_product(example)
    }
}

impl<'a, P> LinearBinaryModel for Model<'a, P>
where
    P: 'a + BinaryProblem,
    P::Example: LinearExample<Scalar = f64>,
{
    fn bias(&self) -> f64 {
        self.bias
    }

    fn weights(&self) -> &<P::Example as LinearExample>::Weights {
        &self.weights
    }
}

impl<'a, P> OptimizableLinearModel for Model<'a, P>
where
    P: 'a + BinaryProblem,
    P::Example: LinearExample<Scalar = f64>,
    P::Identifier: Eq + Ord + Hash + Copy,
    P::Identifiers: Clone,
{
    fn update(&mut self, gradient: Gradient<Self::Example>) {
        let Gradient { bias, weights } = gradient;
        self.bias += bias;
        self.weights.apply_gradient(&weights);
    }
}

impl<'a, P> fmt::Debug for Model<'a, P>
where
    P: 'a + BinaryProblem,
    P::Example: LinearExample,
    <P::Example as LinearExample>::Weights: fmt::Debug,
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

    use crate::model::binary::linear::LinearBinaryModel;

    use crate::label::binary::Label;
    use crate::model::binary::linear::borrowed::Model as BorrowedModel;
    use crate::problem::binary::owned::Problem as OwnedProblem;
    use vectors::dense::heap::DenseVector;

    type Example = DenseVector<f64>;
    type Problem = OwnedProblem<Label, Example>;

    #[test]
    fn new() {
        let problem: Problem =
            OwnedProblem::new((Label::Positive, vec![]), (Label::Negative, vec![]));
        let bias = 42.0;
        let weights = dense_vec![0.1, 0.2, 0.3];
        let subject = BorrowedModel::new(&problem, bias, weights.clone());
        expect!(subject.bias).to(be_equal_to(bias));
        expect!(subject.weights).to(be_equal_to(weights));
    }

    #[test]
    fn default() {
        let problem: Problem =
            OwnedProblem::new((Label::Positive, vec![]), (Label::Negative, vec![]));
        let subject = BorrowedModel::default(&problem);
        expect!(subject.bias).to(be_equal_to(0.0));
        expect!(subject.weights).to(be_equal_to(dense_vec![]));
    }

    #[test]
    fn bias() {
        let problem: Problem =
            OwnedProblem::new((Label::Positive, vec![]), (Label::Negative, vec![]));
        let subject = BorrowedModel::default(&problem);
        expect!(subject.bias()).to(be_equal_to(0.0));
    }

    #[test]
    fn weights() {
        let problem: Problem =
            OwnedProblem::new((Label::Positive, vec![]), (Label::Negative, vec![]));
        let subject = BorrowedModel::default(&problem);
        expect!(subject.weights()).to(be_equal_to(&dense_vec![]));
    }
}
