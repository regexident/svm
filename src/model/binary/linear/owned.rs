// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Linear binary model used for persistence.

use std::fmt;

use example::linear::Trait as ExampleTrait;
use model::binary::linear::Trait as LinearModelTrait;
use model::binary::Trait as ModelTrait;
use problem::binary::Trait as ProblemTrait;
use weights::Trait as WeightsTrait;

use model::binary::linear::borrowed::Model as BorrowedModel;

/// Linear binary model used for persistence.
pub struct Model<E>
    where E: ExampleTrait
{
    bias: f64,
    weights: E::Weights,
}

impl<E> Model<E>
    where E: ExampleTrait
{
    #[inline]
    pub fn new(bias: f64, weights: E::Weights) -> Self {
        Model {
            bias: bias,
            weights: weights,
        }
    }

    #[inline]
    pub fn default() -> Self {
        Model {
            bias: 0.0,
            weights: E::Weights::default(),
        }
    }
}

impl<'a, P> From<BorrowedModel<'a, P>> for Model<P::Example>
    where P: 'a + ProblemTrait,
          P::Example: ExampleTrait
{
    #[inline]
    fn from(borrowed: BorrowedModel<'a, P>) -> Self {
        Self::new(borrowed.bias(), borrowed.weights().clone())
    }
}

impl<E> LinearModelTrait for Model<E>
    where E: ExampleTrait
{
    #[inline]
    fn bias(&self) -> f64 {
        self.bias
    }

    #[inline]
    fn weights(&self) -> &E::Weights {
        &self.weights
    }
}

impl<E> ModelTrait for Model<E>
    where E: ExampleTrait
{
    type Example = E;

    #[inline]
    fn margin(&self, example: &Self::Example) -> f64 {
        self.bias + self.weights.dot_product(example)
    }
}

impl<E> fmt::Debug for Model<E>
    where E: ExampleTrait + fmt::Debug,
          E::Weights: fmt::Debug
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let _ = write!(f, "{{ ");
        let _ = write!(f, "bias: {}, ", self.bias);
        let _ = write!(f, "weights: {:?}", self.weights);
        let _ = write!(f, " }}");
        Ok(())
    }
}
