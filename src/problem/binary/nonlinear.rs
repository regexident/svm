pub use label::Label as LabelTrait;
pub use example::nonlinear::Example as ExampleTrait;
pub use problem::binary::Problem as ProblemTrait;

pub trait Problem<'a>: ProblemTrait {
    type Label: LabelTrait;
    type Example: 'a + ExampleTrait;
    type Iter: Iterator<Item=&'a Self::Example>;
    fn labels(&'a self) -> &'a(Self::Label, Self::Label);
    fn examples(&'a self) -> (Self::Iter, Self::Iter);
}
