// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Problems used to produce models for.

pub mod binary;
pub mod multi;

use std::hash::Hash;
use crate::sampler::Trait as SamplerTrait;
use crate::topic::Trait as TopicTrait;

/// A trait for problems.
pub trait Trait: TopicTrait {
    type Identifier: Eq + Ord + Hash + Copy;
    type Identifiers: IntoIterator<Item = Self::Identifier> + Clone;
    type Sampler: SamplerTrait<Identifier = Self::Identifier>;

    fn identifiers(&self, label: &Self::Label) -> Self::Identifiers;
    fn label(&self, identifier: &Self::Identifier) -> &Self::Label;
    fn example(&self, identifier: &Self::Identifier) -> &Self::Example;
    fn sampler(&self, label: &Self::Label) -> Self::Sampler;
}

pub mod meta {
    pub trait Trait<'a>
    where
        Self: 'a,
    {
        type SubProblem: super::Trait;
        type SubProblems: IntoIterator<Item = Self::SubProblem>;
        fn sub_problems(&'a self) -> Self::SubProblems;
    }
}
