pub use label::Trait as LabelTrait;
pub use example::Trait as ExampleTrait;
pub use example::linear::Trait as LinearExampleTrait;
pub use example::nonlinear::Trait as NonLinearExampleTrait;
pub use problem::binary::Trait as ProblemTrait;
pub use problem::binary::linear::Trait as LinearProblemTrait;
pub use problem::binary::nonlinear::Trait as NonLinearProblemTrait;

use std::slice;

pub struct Problem<L, E>
where L: LabelTrait, E: ExampleTrait {
    labels: (L, L),
    examples: (Vec<E>, Vec<E>),
}

impl<'a, L, E> ProblemTrait for Problem<L, E>
where L: LabelTrait, E: 'a + ExampleTrait {

}

impl<'a, L, E> LinearProblemTrait<'a> for Problem<L, E>
where L: LabelTrait, E: 'a + LinearExampleTrait {
    type Label = L;
    type Example = E;
    type Iter = slice::Iter<'a, E>;

    fn labels(&'a self) -> &'a(L, L) {
        &self.labels
    }

    fn examples(&'a self) -> (Self::Iter, Self::Iter) {
        (self.examples.0.iter(), self.examples.1.iter())
    }
}

impl<'a, L, E> NonLinearProblemTrait<'a> for Problem<L, E>
where L: LabelTrait, E: 'a + NonLinearExampleTrait {
    type Label = L;
    type Example = E;
    type Iter = slice::Iter<'a, E>;

    fn labels(&'a self) -> &'a(L, L) {
        &self.labels
    }

    fn examples(&'a self) -> (Self::Iter, Self::Iter) {
        (self.examples.0.iter(), self.examples.1.iter())
    }
}
