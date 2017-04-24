// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Problem that owns its examples.

use std::ops::Range;
use std::fmt;

use example::Trait as ExampleTrait;
use label::binary::Trait as LabelTrait;
use problem::binary::Trait as BinaryProblemTrait;
use problem::Trait as ProblemTrait;
use topic::binary::Trait as BinaryTopicTrait;
use topic::Trait as TopicTrait;

use sampler::range::Sampler;

/// Binary problem that owns its examples.
pub struct Problem<L, E>
    where L: LabelTrait,
          E: ExampleTrait
{
    labels: (L, L),
    ranges: (Range<usize>, Range<usize>),
    examples: Vec<E>,
}

impl<L, E> Problem<L, E>
    where L: LabelTrait,
          E: ExampleTrait
{
    #[cfg_attr(feature="flame_it", flame)]
    #[cfg_attr(feature="inline_it", inline)]
    pub fn new<I>(lhs: (L, I), rhs: (L, I)) -> Self
        where I: IntoIterator<Item = E>,
              I::IntoIter: ExactSizeIterator
    {
        let ((lhs_label, lhs_into_iter), (rhs_label, rhs_into_iter)) = (lhs, rhs);
        assert!(lhs_label != rhs_label);
        let (lhs_iter, rhs_iter) = (lhs_into_iter.into_iter(), rhs_into_iter.into_iter());
        let (lhs_len, rhs_len) = (lhs_iter.len(), rhs_iter.len());
        let labels = (lhs_label, rhs_label);
        let ranges = (0..lhs_len, lhs_len..(lhs_len + rhs_len));
        let examples = lhs_iter.chain(rhs_iter).collect();
        Problem {
            labels: labels,
            ranges: ranges,
            examples: examples,
        }
    }
}

impl<L, E> TopicTrait for Problem<L, E>
    where L: LabelTrait,
          E: ExampleTrait
{
    type Label = L;
    type Example = E;
}

impl<L, E> BinaryTopicTrait for Problem<L, E>
    where L: LabelTrait,
          E: ExampleTrait
{
    #[cfg_attr(feature="flame_it", flame)]
    #[cfg_attr(feature="inline_it", inline)]
    fn labels(&self) -> (&Self::Label, &Self::Label) {
        (&self.labels.0, &self.labels.1)
    }
}

impl<L, E> ProblemTrait for Problem<L, E>
    where L: LabelTrait,
          E: ExampleTrait
{
    type Identifier = usize;
    type Identifiers = Range<Self::Identifier>;
    type Sampler = Sampler;

    #[cfg_attr(feature="flame_it", flame)]
    #[cfg_attr(feature="inline_it", inline)]
    fn identifiers(&self, label: &Self::Label) -> Self::Identifiers {
        if self.labels.0 == *label {
            self.ranges.0.clone()
        } else if self.labels.1 == *label {
            self.ranges.1.clone()
        } else {
            panic!("Unrecognized label");
        }
    }

    #[cfg_attr(feature="flame_it", flame)]
    #[cfg_attr(feature="inline_it", inline)]
    fn label(&self, identifier: &Self::Identifier) -> &Self::Label {
        if (self.ranges.0.start <= *identifier) && (self.ranges.0.end > *identifier) {
            &self.labels.0
        } else if (self.ranges.1.start <= *identifier) && (self.ranges.1.end > *identifier) {
            &self.labels.1
        } else {
            panic!("Unrecognized identifier");
        }
    }

    #[cfg_attr(feature="flame_it", flame)]
    #[cfg_attr(feature="inline_it", inline)]
    fn example(&self, identifier: &Self::Identifier) -> &E {
        if *identifier < self.examples.len() {
            &self.examples[*identifier]
        } else {
            panic!("Unrecognized identifier");
        }
    }

    #[cfg_attr(feature="flame_it", flame)]
    #[cfg_attr(feature="inline_it", inline)]
    fn sampler(&self, label: &Self::Label) -> Self::Sampler {
        if *label == self.labels.0 {
            Sampler::new(self.ranges.0.clone())
        } else if *label == self.labels.1 {
            Sampler::new(self.ranges.1.clone())
        } else {
            panic!("Unrecognized label");
        }
    }
}

impl<L, E> BinaryProblemTrait for Problem<L, E>
    where L: LabelTrait,
          E: ExampleTrait
{
}

impl<L, E> fmt::Debug for Problem<L, E>
    where L: LabelTrait + fmt::Debug,
          E: ExampleTrait + fmt::Debug
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let _ = write!(f, "{{ ");
        let lhs_count = self.identifiers(&self.labels.0).into_iter().count();
        let _ = write!(f, "{:?}: {:?}, ", self.labels.0, lhs_count);
        let rhs_count = self.identifiers(&self.labels.1).into_iter().count();
        let _ = write!(f, "{:?}: {:?}, ", self.labels.1, rhs_count);
        let _ = write!(f, " }}");
        Ok(())
    }
}
