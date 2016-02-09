use example::Trait as ExampleTrait;

pub trait Trait: ExampleTrait {
    type Weights;
    fn weights<'a, I>(examples: I) -> Self::Weights
    where Self: 'a, I: 'a + Iterator<Item=(f64, &'a Self)>;

    fn update_weights(&self, eta: f64, weights: &mut Self::Weights);
    fn update_weights_batch<I>(eta: f64, weights: &mut Self::Weights, iter: I)
    where I: Iterator<Item=Self>;
    fn margin(&self, rhs: &Self::Weights) -> f64;
}
