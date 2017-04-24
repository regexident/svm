// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Multi-class problem that owns its examples.

use std::ops::Range;
use std::fmt;
use std::collections::HashMap;

use example::Trait as ExampleTrait;
use problem::multi::Trait as MultiProblemTrait;
use problem::Trait as ProblemTrait;
use topic::multi::Trait as MultiTopicTrait;
use topic::Trait as TopicTrait;

use label::multi::Trait as LabelTrait;
use sampler::range::Sampler;

/// Problem that owns its examples.
pub struct Problem<L, E>
    where L: LabelTrait,
          E: ExampleTrait
{
    label_ranges: HashMap<L, Range<usize>>,
    examples: Vec<E>,
}

impl<L, E> Problem<L, E>
    where L: LabelTrait,
          E: ExampleTrait
{
    #[cfg_attr(feature="flame_it", flame)]
    #[cfg_attr(feature="inline_it", inline)]
    pub fn new<I, J>(classes: I) -> Self
        where I: IntoIterator<Item = (L, J)>,
              I::IntoIter: ExactSizeIterator,
              J: IntoIterator<Item = E>,
              J::IntoIter: ExactSizeIterator
    {
        let mut label_ranges = HashMap::new();
        let mut examples = vec![];
        for (label, iter) in classes {
            let start = examples.len();
            for example in iter {
                examples.push(example);
            }
            let end = examples.len() + 1;
            label_ranges.insert(label, start..end);
        }
        Problem {
            label_ranges: label_ranges,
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

impl<L, E> MultiTopicTrait for Problem<L, E>
    where L: LabelTrait,
          E: ExampleTrait
{
    type Labels = Vec<L>;

    #[cfg_attr(feature="flame_it", flame)]
    #[cfg_attr(feature="inline_it", inline)]
    fn labels(&self) -> Self::Labels {
        self.label_ranges
            .keys()
            .cloned()
            .collect()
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
        self.label_ranges[label].clone()
    }

    #[cfg_attr(feature="flame_it", flame)]
    #[cfg_attr(feature="inline_it", inline)]
    fn label(&self, identifier: &Self::Identifier) -> &Self::Label {
        self.label_ranges
            .iter()
            .find(|&(_, ref range)| {
                      // FIXME: Migrate to `Range*::contains` once
                      // https://github.com/rust-lang/rust/issues/32311 has been accepted:
                      // range.contains(identifier)
                      (range.start <= *identifier) && (range.end > *identifier)
                  })
            .map(|(label, _)| label)
            .expect("Unrecognized identifier")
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
        if let Some(range) = self.label_ranges.get(label) {
            Sampler::new(range.clone())
        } else {
            panic!("Unrecognized label");
        }
    }
}

impl<L, E> MultiProblemTrait for Problem<L, E>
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
        for label in self.labels() {
            let count = self.identifiers(&label).into_iter().count();
            let _ = write!(f, "{:?}: {:?}, ", label, count);
        }
        let _ = write!(f, " }}");
        Ok(())
    }
}
