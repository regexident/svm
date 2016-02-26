pub mod owned;

pub use label::Trait as LabelTrait;
pub use example::Trait as ExampleTrait;
pub use example_set::Trait as ExampleSetTrait;
pub use problem::Trait as ProblemTrait;

pub trait Trait: ProblemTrait {
    fn labels(&self) -> (&Self::Label, &Self::Label);
}
