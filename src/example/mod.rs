pub mod vector;

pub trait Example: Clone {
    fn dot(&self, rhs: &Self) -> f64;
}

pub trait LinearExample: Example {
    type Weights;
    fn weights<I>(examples: I) where I: Iterator<Item=(f64, Self)>;
    fn margin(&self, rhs: &Self::Weights) -> f64;
}
