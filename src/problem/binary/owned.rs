// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Problem that owns its examples.

use std::fmt;
use std::ops::Range;

use crate::example::Example;
use crate::label::binary::BinaryLabel;
use crate::problem::Problem as _;
use crate::problem::binary::BinaryProblem;
use crate::topic::Topic;
use crate::topic::binary::BinaryTopic;

use crate::sampler::range::RangeSampler;

/// Binary problem that owns its examples.
pub struct OwnedBinaryProblem<L, E>
where
    L: BinaryLabel,
    E: Example,
{
    labels: (L, L),
    ranges: (Range<usize>, Range<usize>),
    examples: Vec<E>,
}

impl<L, E> OwnedBinaryProblem<L, E>
where
    L: BinaryLabel,
    E: Example,
{
    pub fn new<I>(lhs: (L, I), rhs: (L, I)) -> Self
    where
        I: IntoIterator<Item = E>,
        I::IntoIter: ExactSizeIterator,
    {
        let ((lhs_label, lhs_into_iter), (rhs_label, rhs_into_iter)) = (lhs, rhs);
        assert!(lhs_label != rhs_label);
        let (lhs_iter, rhs_iter) = (lhs_into_iter.into_iter(), rhs_into_iter.into_iter());
        let (lhs_len, rhs_len) = (lhs_iter.len(), rhs_iter.len());
        let labels = (lhs_label, rhs_label);
        let ranges = (0..lhs_len, lhs_len..(lhs_len + rhs_len));
        let examples = lhs_iter.chain(rhs_iter).collect();
        OwnedBinaryProblem {
            labels,
            ranges,
            examples,
        }
    }
}

impl<L, E> Topic for OwnedBinaryProblem<L, E>
where
    L: BinaryLabel,
    E: Example,
{
    type Label = L;
    type Example = E;
}

impl<L, E> BinaryTopic for OwnedBinaryProblem<L, E>
where
    L: BinaryLabel,
    E: Example,
{
    fn labels(&self) -> (&Self::Label, &Self::Label) {
        (&self.labels.0, &self.labels.1)
    }
}

impl<L, E> crate::problem::Problem for OwnedBinaryProblem<L, E>
where
    L: BinaryLabel,
    E: Example,
{
    type Identifier = usize;
    type Identifiers = Range<Self::Identifier>;
    type Sampler = RangeSampler;

    fn identifiers(&self, label: &Self::Label) -> Option<Self::Identifiers> {
        if self.labels.0 == *label {
            Some(self.ranges.0.clone())
        } else if self.labels.1 == *label {
            Some(self.ranges.1.clone())
        } else {
            None
        }
    }

    fn label(&self, identifier: &Self::Identifier) -> Option<&Self::Label> {
        if (self.ranges.0.start <= *identifier) && (self.ranges.0.end > *identifier) {
            Some(&self.labels.0)
        } else if (self.ranges.1.start <= *identifier) && (self.ranges.1.end > *identifier) {
            Some(&self.labels.1)
        } else {
            None
        }
    }

    fn example(&self, identifier: &Self::Identifier) -> Option<&E> {
        if *identifier < self.examples.len() {
            Some(&self.examples[*identifier])
        } else {
            None
        }
    }

    fn sampler(&self, label: &Self::Label) -> Option<Self::Sampler> {
        if *label == self.labels.0 {
            Some(RangeSampler::new(self.ranges.0.clone()))
        } else if *label == self.labels.1 {
            Some(RangeSampler::new(self.ranges.1.clone()))
        } else {
            None
        }
    }
}

impl<L, E> BinaryProblem for OwnedBinaryProblem<L, E>
where
    L: BinaryLabel,
    E: Example,
{
}

impl<L, E> fmt::Debug for OwnedBinaryProblem<L, E>
where
    L: BinaryLabel + fmt::Debug,
    E: Example + fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{{ ")?;
        let lhs_count = self
            .identifiers(&self.labels.0)
            .expect("labels are known to exist in the problem")
            .count();
        write!(f, "{:?}: {:?}, ", self.labels.0, lhs_count)?;
        let rhs_count = self
            .identifiers(&self.labels.1)
            .expect("labels are known to exist in the problem")
            .count();
        write!(f, "{:?}: {:?}, ", self.labels.1, rhs_count)?;
        write!(f, " }}")
    }
}
