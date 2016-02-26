pub mod owned;

pub use label::Trait as LabelTrait;
pub use problem::Trait as ProblemTrait;

pub trait Trait: ProblemTrait {
    fn labels(&self) -> (&Self::Label, &Self::Label);
}
