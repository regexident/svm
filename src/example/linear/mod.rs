use example::Example as ExampleTrait;

pub trait Example: ExampleTrait {
    type Weights;
    fn weights<'a, I>(examples: I) -> Self::Weights
    where Self: 'a, I: 'a + Iterator<Item=(f64, &'a Self)>;
    fn margin(&self, rhs: &Self::Weights) -> f64;
}
