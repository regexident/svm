pub use label::Trait as LabelTrait;
pub use example::Trait as ExampleTrait;
pub use example_set::Trait as ExampleSetTrait;
pub use problem::Trait as ProblemTrait;
pub use problem::binary::Trait as BinaryProblemTrait;

pub use label::binary::Label as BinaryLabel;

use std::fmt;

pub struct Problem<S>([(BinaryLabel, S); 2]) where S: ExampleSetTrait;

impl<S> Problem<S>
    where S: ExampleSetTrait
{
    pub fn new(positive_examples: S, negative_examples: S) -> Self {
        Problem([
            (BinaryLabel::Positive, positive_examples),
            (BinaryLabel::Negative, negative_examples),
        ])
    }
}

impl<S> ProblemTrait for Problem<S>
    where S: ExampleSetTrait
{
    type Label = BinaryLabel;
    type Example = S::Example;
    type ExampleSet = S;

    fn example_set(&self, label: &Self::Label) -> &Self::ExampleSet {
        match label {
            &BinaryLabel::Positive => &(self.0[0]).1,
            &BinaryLabel::Negative => &(self.0[1]).1
        }
    }
}

impl<S> BinaryProblemTrait for Problem<S>
    where S: ExampleSetTrait
{}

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

impl<'a, S> IntoIterator for &'a Problem<S>
where S: ExampleSetTrait + fmt::Debug, {
    type Item = &'a (BinaryLabel, S);
    type IntoIter = Iter<'a, (BinaryLabel, S)>;
    fn into_iter(self) -> Self::IntoIter {
        Iter(self.0.iter())
    }
}

pub struct Iter<'a, E>(<&'a [E] as IntoIterator>::IntoIter) where E: 'a;

impl<'a, T> Iterator for Iter<'a, T> {
    type Item = &'a T;
    fn next(&mut self) -> Option<Self::Item> {
        self.0.next()
    }
}
