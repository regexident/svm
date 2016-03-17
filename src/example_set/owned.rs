pub use example::Trait as ExampleTrait;
pub use example_set::Trait as ExampleSetTrait;

use std::iter::Enumerate;
use std::ops::Range;
use std::fmt;

#[derive(Clone, PartialEq, Eq)]
pub struct ExampleSet<E>(Vec<E>) where E: ExampleTrait;

impl<E> ExampleSet<E> where E: ExampleTrait + Sized
{
    pub fn new(examples: Vec<E>) -> Self {
        ExampleSet(examples)
    }
}

impl<E> ExampleSetTrait for ExampleSet<E> where E: ExampleTrait + Sized
{
    type Identifier = usize;
    type Example = E;
    type Identifiers = Range<usize>;

    fn identifiers(&self) -> Self::Identifiers {
        let len = self.0.len();
        0..len
    }

    fn get(&self, identifier: &Self::Identifier) -> &E {
        &self.0[identifier.clone()]
    }
}

impl<E> fmt::Debug for ExampleSet<E> where E: ExampleTrait + Sized + fmt::Debug
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let mut first = true;
        let _ = write!(f, "[");
        for (identifier, example) in self {
            try! {
                if !first { write!(f, ", {}: {:?}", identifier, example) }
                else { write!(f, "{}: {:?}", identifier, example) }
            }
            first = false;
        }
        let _ = write!(f, "]");
        Ok(())
    }
}

impl<E> IntoIterator for ExampleSet<E> where E: ExampleTrait + Sized
{
    type Item = (usize, E);
    type IntoIter = IntoIter<E>;
    fn into_iter(self) -> Self::IntoIter {
        IntoIter(self.0.into_iter().enumerate())
    }
}

impl<'a, E> IntoIterator for &'a ExampleSet<E> where E: ExampleTrait + Sized
{
    type Item = (usize, &'a E);
    type IntoIter = Iter<'a, E>;
    fn into_iter(self) -> Self::IntoIter {
        Iter(self.0.iter().enumerate())
    }
}

pub struct IntoIter<E>(Enumerate<<Vec<E> as IntoIterator>::IntoIter>);

impl<E> Iterator for IntoIter<E> {
    type Item = (usize, E);
    fn next(&mut self) -> Option<Self::Item> {
        self.0.next()
    }
}

pub struct Iter<'a, E>(Enumerate<<&'a [E] as IntoIterator>::IntoIter>) where E: 'a;

impl<'a, E> Iterator for Iter<'a, E> {
    type Item = (usize, &'a E);
    fn next(&mut self) -> Option<Self::Item> {
        self.0.next()
    }
}
