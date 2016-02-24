pub use label::Trait as LabelTrait;
pub use example::Trait as ExampleTrait;
pub use example::vector::linear::Trait as LinearExampleTrait;
pub use example::vector::nonlinear::Trait as NonLinearExampleTrait;
pub use problem::binary::Trait as ProblemTrait;
pub use problem::binary::linear::Trait as LinearProblemTrait;
pub use problem::binary::nonlinear::Trait as NonLinearProblemTrait;

pub struct Problem<L, E>
    where L: LabelTrait,
          E: ExampleTrait
{
    labels: (L, L),
    examples: (Vec<E>, Vec<E>),
}

impl<L, E> Problem<L, E>
    where L: LabelTrait,
          E: ExampleTrait + Sized {
    pub fn new(labels: (L, L), examples: (Vec<E>, Vec<E>)) -> Self {
        Problem {
            labels: labels,
            examples: examples,
        }
    }
}

impl<L, E> ProblemTrait for Problem<L, E>
    where L: LabelTrait,
          E: ExampleTrait
{}

impl<L, E> LinearProblemTrait for Problem<L, E>
    where L: LabelTrait,
          E: LinearExampleTrait
{
    type Label = L;
    type Example = E;

    fn labels<'a>(&'a self) -> &'a (L, L) {
        &self.labels
    }

    fn examples<'a>(&'a self) -> (&'a [Self::Example], &'a [Self::Example]) {
        (&self.examples.0[..], &self.examples.1[..])
    }
}

impl<L, E> NonLinearProblemTrait for Problem<L, E>
    where L: LabelTrait,
          E: NonLinearExampleTrait
{
    type Label = L;
    type Example = E;

    fn labels<'a>(&'a self) -> &'a (L, L) {
        &self.labels
    }

    fn examples<'a>(&'a self) -> (&'a [Self::Example], &'a [Self::Example]) {
        (&self.examples.0[..], &self.examples.1[..])
    }
}
