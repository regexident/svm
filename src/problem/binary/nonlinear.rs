pub use label::Trait as LabelTrait;
pub use example::nonlinear::Trait as ExampleTrait;
pub use problem::binary::Trait as ProblemTrait;

pub trait Trait<'a>: ProblemTrait {
    type Label: LabelTrait;
    type Example: 'a + ExampleTrait;
    type Iter: Iterator<Item=&'a Self::Example>;
    fn labels(&'a self) -> &'a(Self::Label, Self::Label);
    fn examples(&'a self) -> (Self::Iter, Self::Iter);
}
