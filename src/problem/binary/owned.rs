pub use label::Label as LabelTrait;
pub use example::Example as ExampleTrait;
pub use problem::binary::Problem as ProblemTrait;

use std::slice::Iter;

pub struct Problem<L, E>
where L: LabelTrait, E: ExampleTrait {
    labels: (L, L),
    examples: (Vec<E>, Vec<E>),
}

impl<'a, L, E> ProblemTrait<'a, L, E, Iter<'a, E>> for Problem<L, E>
where L: LabelTrait, E: 'a + ExampleTrait {
    fn labels(&'a self) -> &'a(L, L) {
        &self.labels
    }

    fn examples(&'a self) -> (Iter<'a, E>, Iter<'a, E>) {
        (self.examples.0.iter(), self.examples.1.iter())
    }
}
