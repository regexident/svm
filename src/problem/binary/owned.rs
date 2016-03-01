pub use label::Trait as LabelTrait;
pub use example::Trait as ExampleTrait;
pub use example_set::Trait as ExampleSetTrait;
pub use problem::Trait as ProblemTrait;
pub use problem::binary::Trait as BinaryProblemTrait;

use std::iter::Enumerate;
use std::marker::PhantomData;

pub struct Problem<L, E, S>
    where L: LabelTrait,
          E: ExampleTrait,
          S: ExampleSetTrait<Example = E>
{
    labels: (L, L),
    example_sets: (S, S),
    phantom: PhantomData<E>,
}

impl<L, E, S> Problem<L, E, S>
    where L: LabelTrait,
          E: ExampleTrait,
          S: ExampleSetTrait<Example = E>
{
    pub fn new(labels: (L, L), example_sets: (S, S)) -> Self {
        Problem {
            labels: labels,
            example_sets: example_sets,
            phantom: PhantomData,
        }
    }
}

impl<L, E, S> ProblemTrait for Problem<L, E, S>
    where L: LabelTrait,
          E: ExampleTrait,
          S: ExampleSetTrait<Example = E>
{
    type Label = L;
    type Example = E;
    type ExampleSet = S;

    fn example_set(&self, label: &Self::Label) -> &Self::ExampleSet {
        let &(ref lhs_label, ref rhs_label) = &self.labels;
        if lhs_label == label {
            &self.example_sets.0
        } else if rhs_label == label {
            &self.example_sets.1
        } else {
            panic!("Unknown label.");
        }
    }
}

impl<L, E, S> BinaryProblemTrait for Problem<L, E, S>
    where L: LabelTrait,
          E: ExampleTrait,
          S: ExampleSetTrait<Example = E>
{
    fn labels<'a>(&'a self) -> (&'a L, &'a L) {
        (&self.labels.0, &self.labels.1)
    }
}

impl<S> fmt::Debug for Problem<S>
    where S: ExampleSetTrait + fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let _ = write!(f, "{{ ");
        let _ = write!(f, "positive: {:?}, ", &(self.0[0]).1);
        let _ = write!(f, "negative: {:?}", &(self.0[1]).1);
        let _ = write!(f, " }}");
        Ok(())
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
