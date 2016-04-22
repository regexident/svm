pub mod owned;

pub use problem::Trait as ProblemTrait;

pub use label::binary::Label as BinaryLabel;

pub trait Trait: ProblemTrait where Self: ProblemTrait<Label = BinaryLabel> {}
