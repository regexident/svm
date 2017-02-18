//! Problems used to produce binary models for.

pub mod owned;

use problem::Trait as ProblemTrait;

use label::binary::Label as BinaryLabel;

/// A trait for binary problems.
pub trait Trait: ProblemTrait where Self: ProblemTrait<Label = BinaryLabel> {}
