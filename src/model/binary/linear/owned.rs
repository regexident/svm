// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Linear binary model used for persistence.

use std::fmt;

use example::linear::Trait as ExampleTrait;
use label::binary::Trait as LabelTrait;
use model::binary::linear::Trait as LinearModelTrait;
use model::binary::Trait as ModelTrait;
use problem::binary::Trait as ProblemTrait;
use topic::binary::Trait as BinaryTopicTrait;
use topic::Trait as TopicTrait;
use weights::Trait as WeightsTrait;

use model::binary::linear::borrowed::Model as BorrowedModel;

/// Linear binary model used for persistence.
pub struct Model<L, E>
where
    L: LabelTrait,
    E: ExampleTrait,
{
    labels: (L, L),
    bias: f64,
    weights: E::Weights,
}

impl<L, E> Model<L, E>
where
    L: LabelTrait,
    E: ExampleTrait,
{
    #[cfg_attr(feature = "inline_it", inline)]
    pub fn new(labels: (L, L), bias: f64, weights: E::Weights) -> Self {
        Model {
            labels: labels,
            bias: bias,
            weights: weights,
        }
    }

    #[cfg_attr(feature = "inline_it", inline)]
    pub fn default(labels: (L, L)) -> Self {
        Model {
            labels: labels,
            bias: 0.0,
            weights: E::Weights::default(),
        }
    }
}

impl<'a, P> From<BorrowedModel<'a, P>> for Model<P::Label, P::Example>
where
    P: 'a + ProblemTrait,
    P::Label: LabelTrait,
    P::Example: ExampleTrait<Scalar = f64>,
{
    #[cfg_attr(feature = "inline_it", inline)]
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

impl<L, E> TopicTrait for Model<L, E>
where
    L: LabelTrait,
    E: ExampleTrait,
{
    type Label = L;
    type Example = E;
}

impl<L, E> BinaryTopicTrait for Model<L, E>
where
    L: LabelTrait,
    E: ExampleTrait,
{
    fn labels(&self) -> (&Self::Label, &Self::Label) {
        (&self.labels.0, &self.labels.1)
    }
}

impl<L, E> ModelTrait for Model<L, E>
where
    L: LabelTrait,
    E: ExampleTrait<Scalar = f64>,
{
    #[cfg_attr(feature = "inline_it", inline)]
    fn margin(&self, example: &Self::Example) -> f64 {
        self.bias + self.weights.dot_product(example)
    }
}

impl<L, E> LinearModelTrait for Model<L, E>
where
    L: LabelTrait,
    E: ExampleTrait<Scalar = f64>,
{
    #[cfg_attr(feature = "inline_it", inline)]
    fn bias(&self) -> f64 {
        self.bias
    }

    #[cfg_attr(feature = "inline_it", inline)]
    fn weights(&self) -> &E::Weights {
        &self.weights
    }
}

impl<L, E> fmt::Debug for Model<L, E>
where
    L: LabelTrait + fmt::Debug,
    E: ExampleTrait + fmt::Debug,
    E::Weights: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let _ = write!(f, "{{ ");
        let _ = write!(f, "bias: {}, ", self.bias);
        let _ = write!(f, "weights: {:?}", self.weights);
        let _ = write!(f, " }}");
        Ok(())
    }
}
