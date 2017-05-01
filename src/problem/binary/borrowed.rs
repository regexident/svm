// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Problem that borrows its examples.

use std::fmt;

use label::multi::Trait as MultiLabelTrait;
use problem::binary::Trait as BinaryProblemTrait;
use problem::multi::Trait as MultiProblemTrait;
use problem::Trait as ProblemTrait;
use topic::binary::Trait as BinaryTopicTrait;
use topic::Trait as TopicTrait;

/// Binary problem that borrows its examples.
pub struct Problem<'a, P>
    where P: 'a + MultiProblemTrait,
          P::Label: MultiLabelTrait
{
    problem: &'a P,
    labels: (P::Label, P::Label),
}

impl<'a, P> Problem<'a, P>
    where P: 'a + MultiProblemTrait,
          P::Label: MultiLabelTrait
{
    #[cfg_attr(feature="flame_it", flame)]
    #[cfg_attr(feature="inline_it", inline)]
    pub fn from(problem: &'a P, labels: (P::Label, P::Label)) -> Self {
        assert!(labels.0 != labels.1);
        Problem {
            problem: problem,
            labels: labels,
        }
    }
}

impl<'a, P> TopicTrait for Problem<'a, P>
    where P: 'a + MultiProblemTrait,
          P::Label: MultiLabelTrait
{
    type Label = P::Label;
    type Example = P::Example;
}

impl<'a, P> BinaryTopicTrait for Problem<'a, P>
    where P: 'a + MultiProblemTrait,
          P::Label: MultiLabelTrait
{
    #[cfg_attr(feature="flame_it", flame)]
    #[cfg_attr(feature="inline_it", inline)]
    fn labels(&self) -> (&Self::Label, &Self::Label) {
        (&self.labels.0, &self.labels.1)
    }
}

impl<'a, P> ProblemTrait for Problem<'a, P>
    where P: 'a + MultiProblemTrait,
          P::Label: MultiLabelTrait
{
    type Identifier = P::Identifier;
    type Identifiers = P::Identifiers;
    type Sampler = P::Sampler;

    #[cfg_attr(feature="flame_it", flame)]
    #[cfg_attr(feature="inline_it", inline)]
    fn identifiers(&self, label: &Self::Label) -> Self::Identifiers {
        // FIXME!!!
        self.problem.identifiers(label)
    }

    #[cfg_attr(feature="flame_it", flame)]
    #[cfg_attr(feature="inline_it", inline)]
    fn label(&self, identifier: &Self::Identifier) -> &Self::Label {
        // FIXME!!!
        self.problem.label(identifier)
    }

    #[cfg_attr(feature="flame_it", flame)]
    #[cfg_attr(feature="inline_it", inline)]
    fn example(&self, identifier: &Self::Identifier) -> &P::Example {
        self.problem.example(identifier)
    }

    #[cfg_attr(feature="flame_it", flame)]
    #[cfg_attr(feature="inline_it", inline)]
    fn sampler(&self, label: &Self::Label) -> Self::Sampler {
        self.problem.sampler(label)
    }
}

impl<'a, P> BinaryProblemTrait for Problem<'a, P>
    where P: 'a + MultiProblemTrait,
          P::Label: MultiLabelTrait
{
}

impl<'a, P> fmt::Debug for Problem<'a, P>
    where P: 'a + MultiProblemTrait + fmt::Debug,
          P::Label: MultiLabelTrait + fmt::Debug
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
