pub use label::Label as LabelTrait;
pub use example::Example as ExampleTrait;
pub use problem::binary::Problem as ProblemTrait;

use std::slice::Iter;

pub struct Problem<L, E>
where L: LabelTrait, E: ExampleTrait {
    labels: (L, L),
    examples: (Vec<E>, Vec<E>),
}

impl<'a, L, E> ProblemTrait<'a> for Problem<L, E>
where L: LabelTrait, E: 'a + ExampleTrait {
    type Label = L;
    type Example = E;
    type Iter = Iter<'a, E>;
    fn labels(&'a self) -> &'a(L, L) {
        &self.labels
    }

    fn examples(&'a self) -> (Self::Iter, Self::Iter) {
        (self.examples.0.iter(), self.examples.1.iter())
    }
}
