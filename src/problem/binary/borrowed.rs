// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Problem that borrows its examples.

use std::fmt;

use crate::label::multi::MultiLabel;
use crate::problem::Problem as _;
use crate::problem::binary::BinaryProblem;
use crate::problem::multi::MultiProblem;
use crate::topic::Topic;
use crate::topic::binary::BinaryTopic;

/// Binary problem that borrows its examples.
pub struct BorrowedBinaryProblem<'a, P>
where
    P: 'a + MultiProblem,
    P::Label: MultiLabel,
{
    problem: &'a P,
    labels: (P::Label, P::Label),
}

impl<'a, P> BorrowedBinaryProblem<'a, P>
where
    P: 'a + MultiProblem,
    P::Label: MultiLabel,
{
    pub fn from(problem: &'a P, labels: (P::Label, P::Label)) -> Self {
        assert!(labels.0 != labels.1);
        BorrowedBinaryProblem { problem, labels }
    }
}

impl<'a, P> Topic for BorrowedBinaryProblem<'a, P>
where
    P: 'a + MultiProblem,
    P::Label: MultiLabel,
{
    type Label = P::Label;
    type Example = P::Example;
}

impl<'a, P> BinaryTopic for BorrowedBinaryProblem<'a, P>
where
    P: 'a + MultiProblem,
    P::Label: MultiLabel,
{
    fn labels(&self) -> (&Self::Label, &Self::Label) {
        (&self.labels.0, &self.labels.1)
    }
}

impl<'a, P> crate::problem::Problem for BorrowedBinaryProblem<'a, P>
where
    P: 'a + MultiProblem,
    P::Label: MultiLabel,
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

    fn example(&self, identifier: &Self::Identifier) -> Option<&P::Example> {
        self.problem.example(identifier)
    }

    fn sampler(&self, label: &Self::Label) -> Option<Self::Sampler> {
        self.problem.sampler(label)
    }
}

impl<'a, P> BinaryProblem for BorrowedBinaryProblem<'a, P>
where
    P: 'a + MultiProblem,
    P::Label: MultiLabel,
{
}

impl<'a, P> fmt::Debug for BorrowedBinaryProblem<'a, P>
where
    P: 'a + MultiProblem + fmt::Debug,
    P::Label: MultiLabel + fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{{ ")?;
        let lhs_count = self
            .identifiers(&self.labels.0)
            .expect("labels are known to exist in the problem")
            .into_iter()
            .count();
        write!(f, "{:?}: {:?}, ", self.labels.0, lhs_count)?;
        let rhs_count = self
            .identifiers(&self.labels.1)
            .expect("labels are known to exist in the problem")
            .into_iter()
            .count();
        write!(f, "{:?}: {:?}, ", self.labels.1, rhs_count)?;
        write!(f, " }}")
    }
}
