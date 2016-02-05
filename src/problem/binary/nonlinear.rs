pub use label::Trait as LabelTrait;
pub use example::nonlinear::Trait as NonLinearExampleTrait;
pub use problem::binary::Trait as ProblemTrait;

pub trait Trait: ProblemTrait {
    type Label: LabelTrait;
    type Example: NonLinearExampleTrait;
    fn labels<'a>(&'a self) -> &'a(Self::Label, Self::Label);
    fn examples<'a>(&'a self) -> (&'a[Self::Example], &'a[Self::Example]);
}
