// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Problems used to produce models for.

pub mod binary;
pub mod multi;

use crate::sampler::Sampler;
use crate::topic::Topic;
use std::hash::Hash;

/// A trait for problems.
pub trait Problem: Topic {
    type Identifier: Eq + Ord + Hash + Copy;
    type Identifiers: IntoIterator<Item = Self::Identifier> + Clone;
    type Sampler: Sampler<Identifier = Self::Identifier>;

    fn identifiers(&self, label: &Self::Label) -> Option<Self::Identifiers>;
    fn label(&self, identifier: &Self::Identifier) -> Option<&Self::Label>;
    fn example(&self, identifier: &Self::Identifier) -> Option<&Self::Example>;
    fn sampler(&self, label: &Self::Label) -> Option<Self::Sampler>;
}

pub mod meta {
    pub trait MetaProblem<'a>
    where
        Self: 'a,
    {
        type SubProblem: super::Problem;
        type SubProblems: IntoIterator<Item = Self::SubProblem>;
        fn sub_problems(&'a self) -> Self::SubProblems;
    }
}
