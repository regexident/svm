pub use label::Trait as LabelTrait;
pub use example::vector::nonlinear::Trait as ExampleTrait;
pub use problem::binary::Trait as ProblemTrait;

pub trait Trait: ProblemTrait {
    type Label: LabelTrait;
    type Example: ExampleTrait;
    fn labels<'a>(&'a self) -> &'a (Self::Label, Self::Label);
    fn examples<'a>(&'a self) -> (&'a [Self::Example], &'a [Self::Example]);
}
