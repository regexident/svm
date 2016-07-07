use std::ops::Range;
use std::fmt;

use example::Trait as ExampleTrait;
use problem::Trait as ProblemTrait;
use problem::binary::Trait as BinaryProblemTrait;

use label::binary::Label as BinaryLabel;

pub struct Problem<E>
    where E: ExampleTrait
{
    examples: Vec<E>,
    identifiers: (Range<usize>, Range<usize>),
}

impl<E> Problem<E>
    where E: ExampleTrait
{
    #[inline]
    pub fn new<I>(positive: I, negative: I) -> Self
        where I: IntoIterator<Item = E>,
              I::IntoIter: ExactSizeIterator
    {
        let iters = (positive.into_iter(), negative.into_iter());
        let counts = (iters.0.len(), iters.1.len());
        let identifiers = (0..(counts.0), (counts.0)..(counts.0 + counts.1));
        let examples: Vec<_> = iters.0.chain(iters.1).collect();
        Problem {
            examples: examples,
            identifiers: identifiers,
        }
    }
}

impl<E> ProblemTrait for Problem<E>
    where E: ExampleTrait
{
    type Label = BinaryLabel;
    type Example = E;
    type Identifier = usize;
    type Identifiers = Range<usize>;

    #[inline]
    fn identifiers(&self, label: &Self::Label) -> Self::Identifiers {
        match *label {
            BinaryLabel::Positive => (self.identifiers.0).clone(),
            BinaryLabel::Negative => (self.identifiers.1).clone(),
        }
    }

    #[inline]
    fn example(&self, identifier: &Self::Identifier) -> Option<&E> {
        if *identifier < self.examples.len() {
            Some(&self.examples[*identifier])
        } else {
            None
        }
    }
}

impl<E> BinaryProblemTrait for Problem<E> where E: ExampleTrait {}

impl<E> fmt::Debug for Problem<E>
    where E: ExampleTrait + fmt::Debug
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let _ = write!(f, "{{ ");
        let _ = write!(f, "examples: {:?}, ", self.examples);
        let _ = write!(f, "positive: {:?}, ", self.identifiers.0);
        let _ = write!(f, "negative: {:?}", self.identifiers.1);
        let _ = write!(f, " }}");
        Ok(())
    }
}
