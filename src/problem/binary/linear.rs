pub use label::Label as LabelTrait;
pub use example::linear::Example as ExampleTrait;

pub trait Problem<'a> {
    type Label: LabelTrait;
    type Example: 'a + ExampleTrait;
    type Iter: Iterator<Item=&'a Self::Example>;
    fn labels(&'a self) -> &'a(Self::Label, Self::Label);
    fn examples(&'a self) -> (Self::Iter, Self::Iter);
}
