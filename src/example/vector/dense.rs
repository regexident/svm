use std::{cmp, iter, slice, vec, fmt};

pub use std::iter::IntoIterator;
pub use std::iter::FromIterator;

pub use example::Example as ExampleTrait;
pub use example::linear::Example as LinearExampleTrait;
pub use example::nonlinear::Example as NonLinearExampleTrait;

#[derive(Clone, PartialEq)]
pub struct Dense<T: Clone>(Vec<T>);

impl<T> Dense<T>
where T: Clone {
    pub fn new(value: T, length: usize) -> Dense<T>
    where T: Clone {
        Dense(vec![value; length])
    }

    fn len(&self) -> usize {
        self.0.len()
    }

    fn zip<'a, U>(&'a self, rhs: &'a Dense<U>)
    -> iter::Zip<slice::Iter<'a, T>, slice::Iter<'a, U>>
    where U: Clone {
        self.0.iter().zip(rhs.0.iter())
    }
}

impl<T> ExampleTrait for Dense<T>
where T: Clone {}

impl<T> LinearExampleTrait for Dense<T>
where T: Clone + Into<f64> {
    type Weights = Dense<f64>;

    fn weights<'a, I>(examples: I) -> Self::Weights
    where Self: 'a, T: 'a, I: 'a + Iterator<Item=(f64, &'a Self)> {
        let mut weights: Vec<f64> = vec![];
        for (alpha, example) in examples {
            let weights_len = cmp::max(weights.len(), example.len());
            weights.resize(weights_len, 0.0);
            for (index, value) in example.into_iter().enumerate() {
                weights[index] += value.clone().into() * alpha;
            }
        }
        Self::Weights::from_iter(weights)
    }

    fn margin(&self, rhs: &Self::Weights) -> f64 {
        self.zip(rhs).fold(0.0f64, |sum, (lhs, rhs)| {
            sum + (lhs.clone().into() * rhs.clone())
        }).into()
    }
}

impl<T> NonLinearExampleTrait for Dense<T>
where T: Clone + Into<f64> {
    fn dot(&self, rhs: &Self) -> f64 {
        self.zip(rhs).fold(0.0f64, |sum, (lhs, rhs)| {
            sum + (lhs.clone().into() * rhs.clone().into())
        }).into()
    }
}

impl<T> FromIterator<T> for Dense<T>
where T: Clone {
    fn from_iter<I: IntoIterator<Item=T>>(iter: I) -> Self {
        Dense(Vec::from_iter(iter))
    }
}

impl<T> IntoIterator for Dense<T>
where T: Clone {
    type Item = T;
    type IntoIter = DenseIntoIter<T>;
    fn into_iter(self) -> Self::IntoIter {
        DenseIntoIter(self.0.into_iter())
    }
}

impl<'a, T> IntoIterator for &'a Dense<T>
where T: Clone {
    type Item = &'a T;
    type IntoIter = DenseIter<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        DenseIter(self.0.iter())
    }
}

impl<T> fmt::Debug for Dense<T>
where T: Clone + fmt::Display {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "Dense{}", self)
    }
}

impl<T> fmt::Display for Dense<T>
where T: Clone + fmt::Display {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let mut first = true;
        let _ = write!(f, "[");
        for item in &self.0 {
            try! {
                if !first { write!(f, ", {}", item) }
                else { write!(f, "{}", item) }
            }
            first = false;
        }
        let _ = write!(f, "]");
        Ok(())
    }
}

pub struct DenseIntoIter<T>(vec::IntoIter<T>);

impl<T> Iterator for DenseIntoIter<T> {
    type Item = T;
    fn next(&mut self) -> Option<Self::Item> {
        self.0.next()
    }
}

pub struct DenseIter<'a, T>(slice::Iter<'a, T>)
where T: 'a;

impl<'a, T> Iterator for DenseIter<'a, T> {
    type Item = &'a T;
    fn next(&mut self) -> Option<Self::Item> {
        self.0.next()
    }
}

#[cfg(test)]
mod test {
    use expectest::prelude::*;

    use super::*;

    #[test]
    fn new() {
        let v1 = Dense::new(0.0, 5);
        let v2 = Dense::from_iter(vec![0.0, 0.0, 0.0, 0.0, 0.0].into_iter());
        expect!(v1).to(be_equal_to(v2));
    }

    #[test]
    fn from_and_into_iter() {
        let v1 = vec![0.1, 0.2, 0.3, 0.4, 0.5];
        let v2 = Dense::from_iter(v1.clone().into_iter());
        let v3: Vec<_> = v2.into_iter().collect();
        expect!(v1).to(be_equal_to(v3));
    }

    #[test]
    fn display() {
        let v = Dense::from_iter(vec![0.0, 0.25, 0.5, 0.75, 1.0].into_iter());
        expect!(format!("{}", v)).to(be_equal_to("[0, 0.25, 0.5, 0.75, 1]"));
    }

    #[test]
    fn debug() {
        let v = Dense::from_iter(vec![0.0, 0.25, 0.5, 0.75, 1.0].into_iter());
        expect!(format!("{:?}", v)).to(be_equal_to("Dense[0, 0.25, 0.5, 0.75, 1]"));
    }

    #[test]
    fn dot() {
        let v1 = Dense::from_iter(vec![0.0, 1.0, 2.0, 3.0, 4.0].into_iter());
        let v2 = Dense::from_iter(vec![1.0, 2.0, 3.0, 4.0, 0.0].into_iter());
        let result = v1.dot(&v2);
        expect!(result).to(be_equal_to((1.0 * 2.0) + (2.0 * 3.0) + (3.0 * 4.0)));
    }
}
