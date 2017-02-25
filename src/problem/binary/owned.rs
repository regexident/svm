// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Problem that owns its examples.

use std::ops::Range;
use std::fmt;

use example::Trait as ExampleTrait;
use problem::binary::Trait as BinaryProblemTrait;
use problem::Trait as ProblemTrait;

use label::binary::Label as BinaryLabel;

/// Binary problem that owns its examples.
pub struct Problem<E>
    where E: ExampleTrait
{
    examples: Vec<E>,
    pos_len: usize,
    neg_len: usize,
}

impl<E> Problem<E>
    where E: ExampleTrait
{
    pub fn new<I>(positive: I, negative: I) -> Self
        where I: IntoIterator<Item = E>,
              I::IntoIter: ExactSizeIterator
    {
        let (pos_iter, neg_iter) = (positive.into_iter(), negative.into_iter());
        let (pos_len, neg_len) = (pos_iter.len(), neg_iter.len());
        let examples = pos_iter.chain(neg_iter).collect();
        Problem {
            examples: examples,
            pos_len: pos_len,
            neg_len: neg_len,
        }
    }
}

impl<E> ProblemTrait for Problem<E>
    where E: ExampleTrait
{
    type Label = BinaryLabel;
    type Example = E;
    type Identifier = usize;
    type Identifiers = Range<usize>;

    #[inline]
    fn identifiers(&self) -> Self::Identifiers {
        0..(self.examples.len())
    }

    #[inline]
    fn identifiers_for(&self, label: &Self::Label) -> Self::Identifiers {
        match *label {
            BinaryLabel::Positive => 0..(self.pos_len),
            BinaryLabel::Negative => (self.pos_len)..(self.pos_len + self.neg_len),
        }
    }

    #[inline]
    fn label(&self, identifier: &Self::Identifier) -> Self::Label {
        // FIXME: Migrate to `Range*::contains` once
        // https://github.com/rust-lang/rust/issues/32311 has been accepted:
        let pos_range = self.identifiers_for(&BinaryLabel::Positive);
        if (pos_range.start <= *identifier) && (pos_range.end > *identifier) {
            // if *identifier < self.pos_len {
            return BinaryLabel::Positive;
        }
        let neg_range = self.identifiers_for(&BinaryLabel::Negative);
        if (neg_range.start <= *identifier) && (neg_range.end > *identifier) {
            return BinaryLabel::Negative;
        }
        panic!("Unrecognized identifier");
    }

    #[inline]
    fn example(&self, identifier: &Self::Identifier) -> &E {
        if *identifier < self.examples.len() {
            &self.examples[*identifier]
        } else {
            panic!("Unrecognized identifier");
        }
    }
}

impl<E> BinaryProblemTrait for Problem<E> where E: ExampleTrait {}

impl<E> fmt::Debug for Problem<E>
    where E: ExampleTrait + fmt::Debug
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let pos_range = self.identifiers_for(&BinaryLabel::Positive);
        let neg_range = self.identifiers_for(&BinaryLabel::Negative);
        let positives: Vec<_> = self.examples[pos_range].to_owned();
        let negatives: Vec<_> = self.examples[neg_range].to_owned();
        let _ = write!(f, "{{ ");
        let _ = write!(f, "positive: {:?}, ", positives);
        let _ = write!(f, "negative: {:?}", negatives);
        let _ = write!(f, " }}");
        Ok(())
    }
}
