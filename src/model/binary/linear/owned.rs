// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Linear binary model used for persistence.

use std::fmt;

use crate::example::linear::LinearExample;
use crate::label::binary::BinaryLabel;
use crate::model::binary::BinaryModel;
use crate::model::binary::linear::LinearBinaryModel;
use crate::problem::binary::BinaryProblem;
use crate::topic::Topic;
use crate::topic::binary::BinaryTopic;
use crate::weights::Weights;

use crate::model::binary::linear::borrowed::BorrowedLinearBinaryModel as BorrowedModel;

/// Linear binary model used for persistence.
pub struct OwnedLinearBinaryModel<L, E>
where
    L: BinaryLabel,
    E: LinearExample,
{
    labels: (L, L),
    bias: f64,
    weights: E::Weights,
}

impl<L, E> OwnedLinearBinaryModel<L, E>
where
    L: BinaryLabel,
    E: LinearExample,
{
    pub fn new(labels: (L, L), bias: f64, weights: E::Weights) -> Self {
        OwnedLinearBinaryModel {
            labels,
            bias,
            weights,
        }
    }

    pub fn default(labels: (L, L)) -> Self {
        OwnedLinearBinaryModel {
            labels,
            bias: 0.0,
            weights: E::Weights::default(),
        }
    }
}

impl<'a, P> From<BorrowedModel<'a, P>> for OwnedLinearBinaryModel<P::Label, P::Example>
where
    P: 'a + BinaryProblem,
    P::Label: BinaryLabel,
    P::Example: LinearExample<Scalar = f64>,
{
    fn from(borrowed: BorrowedModel<'a, P>) -> Self {
        let labels = {
            let (lhs_label, rhs_label) = borrowed.labels();
            (lhs_label.clone(), rhs_label.clone())
        };
        let bias = borrowed.bias();
        let weights = borrowed.weights().clone();
        Self::new(labels, bias, weights)
    }
}

impl<L, E> Topic for OwnedLinearBinaryModel<L, E>
where
    L: BinaryLabel,
    E: LinearExample,
{
    type Label = L;
    type Example = E;
}

impl<L, E> BinaryTopic for OwnedLinearBinaryModel<L, E>
where
    L: BinaryLabel,
    E: LinearExample,
{
    fn labels(&self) -> (&Self::Label, &Self::Label) {
        (&self.labels.0, &self.labels.1)
    }
}

impl<L, E> BinaryModel for OwnedLinearBinaryModel<L, E>
where
    L: BinaryLabel,
    E: LinearExample<Scalar = f64>,
{
    fn margin(&self, example: &Self::Example) -> f64 {
        self.bias + self.weights.dot_product(example)
    }
}

impl<L, E> LinearBinaryModel for OwnedLinearBinaryModel<L, E>
where
    L: BinaryLabel,
    E: LinearExample<Scalar = f64>,
{
    fn bias(&self) -> f64 {
        self.bias
    }

    fn weights(&self) -> &E::Weights {
        &self.weights
    }
}

impl<L, E> fmt::Debug for OwnedLinearBinaryModel<L, E>
where
    L: BinaryLabel + fmt::Debug,
    E: LinearExample + fmt::Debug,
    E::Weights: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{{ ")?;
        write!(f, "bias: {}, ", self.bias)?;
        write!(f, "weights: {:?}", self.weights)?;
        write!(f, " }}")
    }
}
