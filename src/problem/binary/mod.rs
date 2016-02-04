pub mod owned;

use label::Label as LabelTrait;
use example::Example as ExampleTrait;

pub trait Problem<'a, L, E, I>
where L: LabelTrait, E: 'a + ExampleTrait, I: Iterator<Item=&'a E> {
    fn labels(&'a self) -> &'a(L, L);
    fn examples(&'a self) -> (I, I);
}
