pub mod item;

use std::fmt;
pub use std::ops::{Add, Sub, Mul, Div};
pub use std::iter::{IntoIterator, FromIterator, Enumerate};

pub use example::vector::nonlinear::Dot;
pub use example::vector::linear::AddScaled;
pub use example::Trait as ExampleTrait;
pub use example::vector::Trait as VectorExampleTrait;

pub use example::vector::dense::item::Item;

#[macro_export]
macro_rules! dense_vec {
    ($elem:expr; $n:expr) => {
        Vector::from_iter(vec![$elem; $n])
    };
    ($($x:expr),*) => {
        Vector::from_iter(vec![$($x),*])
    };
    ($($x:expr,)*) => {
        Vector::from_iter(vec![$($x,),*])
    };
}

/// A dense vector representation with efficient iteration.
#[derive(Clone, PartialEq)]
pub struct Vector<T>(Vec<Item<T>>);

impl<T> Vector<T> {
    pub fn new(items: Vec<Item<T>>) -> Vector<T> {
        Vector(items)
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl<T> ExampleTrait for Vector<T> where T: Clone
{}

impl<T> VectorExampleTrait for Vector<T> where T: Clone
{
    // type Values = Enumerate<IntoIter<T>>;
    // fn values(self) -> Self::Values {
    //     self.into_iter().enumerate()
    // }
}

impl<'a, T> ExampleTrait for &'a Vector<T> where T: Clone
{}

impl<'a, T> VectorExampleTrait for &'a Vector<T> where T: Clone
{
    // type Values = Enumerate<Iter<'a, T>>;
    // fn values(self) -> Self::Values {
    //     self.into_iter().enumerate()
    // }
}

impl<T> FromIterator<T> for Vector<T> where T: Clone
{
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        let items = iter.into_iter().map(Item);
        Vector::new(items.collect())
    }
}

impl<T> IntoIterator for Vector<T> {
    type Item = T;
    type IntoIter = IntoIter<T>;
    fn into_iter(self) -> Self::IntoIter {
        IntoIter(self.0.into_iter())
    }
}

impl<'a, T> IntoIterator for &'a Vector<T> {
    type Item = &'a T;
    type IntoIter = Iter<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        Iter(self.0.iter())
    }
}

impl<T, U, I> Dot<I> for Vector<T>
    where T: Into<f64>,
          U: Into<f64>,
          I: IntoIterator<Item = U>
{
    type Output = f64;
    fn dot(self, rhs: I) -> Self::Output {
        self.into_iter()
            .zip(rhs)
            .fold(0.0f64, |sum, (lhs, rhs)| sum + (lhs.into() * rhs.into()))
            .into()
    }
}

impl<'a, T, U, I> Dot<I> for &'a Vector<T>
    where T: Clone + Into<f64>,
          U: Clone + Into<f64>,
          I: IntoIterator<Item = U>
{
    type Output = f64;
    fn dot(self, rhs: I) -> Self::Output {
        self.into_iter()
            .zip(rhs)
            .fold(0.0f64,
                  |sum, (lhs, rhs)| sum + (lhs.clone().into() * rhs.clone().into()))
            .into()
    }
}

impl<T, U> AddScaled<Vector<U>, f64> for Vector<T>
    where T: Clone + Add<T, Output = T> + From<f64>,
          U: Clone + Into<f64>
{
    type Output = Vector<T>;
    fn add_scaled(mut self, rhs: Vector<U>, scale: f64) -> Self::Output {
        for (lhs, rhs) in self.0.iter_mut().zip(rhs) {
            let scaled_rhs: T = (rhs.into() * scale).into();
            *lhs = lhs.clone() + scaled_rhs;
        }
        self
    }
}

impl<'a, T, U> AddScaled<Vector<U>, f64> for &'a Vector<T>
    where T: Clone + Add<T, Output = T> + From<f64>,
          U: Clone + Into<f64>
{
    type Output = Vector<T>;
    fn add_scaled(self, rhs: Vector<U>, scale: f64) -> Self::Output {
        self.clone().add_scaled(rhs, scale)
    }
}

impl<T, U, I> Add<I> for Vector<T>
    where T: Clone + Add<T, Output = T>,
          U: Clone + Into<T>,
          I: IntoIterator<Item = U>
{
    type Output = Vector<T>;
    fn add(mut self, rhs: I) -> Self::Output {
        for (lhs, rhs) in self.0.iter_mut().zip(rhs) {
            *lhs = lhs.clone() + rhs.into();
        }
        self
    }
}

impl<'a, T, U, I> Add<I> for &'a Vector<T>
    where T: Clone + Add<T, Output = T>,
          U: Clone + Into<T>,
          I: IntoIterator<Item = U>
{
    type Output = Vector<T>;
    fn add(self, rhs: I) -> Self::Output {
        self.clone() + rhs
    }
}

impl<T, U, I> Sub<I> for Vector<T>
    where T: Clone + Sub<T, Output = T>,
          U: Clone + Into<T>,
          I: IntoIterator<Item = U>
{
    type Output = Vector<T>;
    fn sub(mut self, rhs: I) -> Self::Output {
        for (lhs, rhs) in self.0.iter_mut().zip(rhs) {
            *lhs = lhs.clone() - rhs.into();
        }
        self
    }
}

impl<'a, T, U, I> Sub<I> for &'a Vector<T>
    where T: Clone + Sub<T, Output = T>,
          U: Clone + Into<T>,
          I: IntoIterator<Item = U>
{
    type Output = Vector<T>;
    fn sub(self, rhs: I) -> Self::Output {
        self.clone() - rhs
    }
}

impl<T, U> Mul<U> for Vector<T>
    where T: Clone + Mul<T, Output = T>,
          U: Clone + Into<T>
{
    type Output = Vector<T>;
    fn mul(mut self, rhs: U) -> Self::Output {
        let rhs_as_t = rhs.into();
        for lhs in &mut self.0 {
            *lhs = lhs.clone() * rhs_as_t.clone();
        }
        self
    }
}

impl<'a, T, U> Mul<U> for &'a Vector<T>
    where T: Clone + Mul<T, Output = T>,
          U: Clone + Into<T>
{
    type Output = Vector<T>;
    fn mul(self, rhs: U) -> Self::Output {
        self.clone() * rhs
    }
}

impl<T, U> Div<U> for Vector<T>
    where T: Clone + Div<T, Output = T>,
          U: Clone + Into<T>
{
    type Output = Vector<T>;
    fn div(mut self, rhs: U) -> Self::Output {
        let rhs_as_t = rhs.into();
        for lhs in &mut self.0 {
            *lhs = lhs.clone() / rhs_as_t.clone();
        }
        self
    }
}

impl<'a, T, U> Div<U> for &'a Vector<T>
    where T: Clone + Div<T, Output = T>,
          U: Clone + Into<T>
{
    type Output = Vector<T>;
    fn div(self, rhs: U) -> Self::Output {
        self.clone() / rhs
    }
}

impl<T> fmt::Debug for Vector<T> where T: Clone + fmt::Display
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "Vector{}", self)
    }
}

impl<T> fmt::Display for Vector<T> where T: Clone + fmt::Display
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let mut first = true;
        let _ = write!(f, "[");
        for item in self.into_iter() {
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

pub struct IntoIter<T>(<Vec<Item<T>> as IntoIterator>::IntoIter);

impl<T> Iterator for IntoIter<T> {
    type Item = T;
    fn next(&mut self) -> Option<Self::Item> {
        self.0.next().map(|i| i.0)
    }
}

pub struct Iter<'a, T>(<&'a [Item<T>] as IntoIterator>::IntoIter) where T: 'a;

impl<'a, T> Iterator for Iter<'a, T> {
    type Item = &'a T;
    fn next(&mut self) -> Option<Self::Item> {
        self.0.next().map(|i| &i.0)
    }
}

#[cfg(test)]
mod test {
    use expectest::prelude::*;

    use super::*;

    macro_rules! itemize {
        ($vec:expr) => {
            $vec.into_iter().map(|v| Item::from(v)).collect()
        };
    }

    #[test]
    fn dense_vec() {
        let (value, count) = (0.0, 5);
        let values = vec![value; count];
        let items: Vec<_> = itemize!(values.clone());
        let subject = dense_vec![value; count];
        expect!(subject.0).to(be_equal_to(items));
    }

    #[test]
    fn new() {
        let items: Vec<_> = itemize!(vec![0.0; 5]);
        let subject = Vector::new(items.clone());
        expect!(subject.0).to(be_equal_to(items));
    }

    #[test]
    fn from_iter() {
        let values = vec![0.1, 0.2, 0.3, 0.4, 0.5];
        let items: Vec<_> = itemize!(values.clone());
        let subject = Vector::from_iter(values.clone());
        expect!(subject.0).to(be_equal_to(items));
    }

    #[test]
    fn into_iter() {
        let values = vec![0.1, 0.2, 0.3, 0.4, 0.5];
        let subject = Vector::from_iter(values.clone());
        let output: Vec<_> = subject.into_iter().collect();
        expect!(output).to(be_equal_to(values));
    }

    #[test]
    fn dot() {
        let subject = dense_vec![0.0, 0.5, 1.0, 2.0, 4.0];
        let other = vec![0.1, 0.2, 0.3, 0.4, 0.0];
        let dot = subject.dot(other);
        expect!(dot).to(be_close_to(1.2));
    }

    #[test]
    fn dot_from_ref() {
        let subject = dense_vec![0.0, 0.5, 1.0, 2.0, 4.0];
        let other = vec![0.1, 0.2, 0.3, 0.4, 0.0];
        let dot = (&subject).dot(other);
        expect!(dot).to(be_close_to(1.2));
    }

    #[test]
    fn add_scaled() {
        let subject = dense_vec![0.0, 0.5, 1.0, 2.0, 3.0];
        let other = dense_vec![2.0, 1.0, 0.0, -1.0, -2.0];
        let expected = dense_vec![4.0, 2.5, 1.0, 0.0, -1.0];
        let result = subject.add_scaled(other, 2.0);
        expect!(result).to(be_equal_to(expected));
    }

    #[test]
    fn add_scaled_from_ref() {
        let subject = dense_vec![0.0, 0.5, 1.0, 2.0, 3.0];
        let other = dense_vec![2.0, 1.0, 0.0, -1.0, -2.0];
        let expected = dense_vec![4.0, 2.5, 1.0, 0.0, -1.0];
        let result = (&subject).add_scaled(other, 2.0);
        expect!(result).to(be_equal_to(expected));
    }

    #[test]
    fn add() {
        let subject = dense_vec![0.0, 0.5, 1.0, 2.0, 3.0];
        let other = dense_vec![2.0, 1.0, 0.0, -1.0, -2.0];
        let expected = dense_vec![2.0, 1.5, 1.0, 1.0, 1.0];
        let result = subject + other;
        expect!(result).to(be_equal_to(expected));
    }

    #[test]
    fn add_from_ref() {
        let subject = dense_vec![0.0, 0.5, 1.0, 2.0, 3.0];
        let other = dense_vec![2.0, 1.0, 0.0, -1.0, -2.0];
        let expected = dense_vec![2.0, 1.5, 1.0, 1.0, 1.0];
        let result = (&subject) + other;
        expect!(result).to(be_equal_to(expected));
    }

    #[test]
    fn sub() {
        let subject = dense_vec![2.0, 1.5, 1.0, 1.0, 1.0];
        let other = dense_vec![2.0, 1.0, 0.0, -1.0, -2.0];
        let expected = dense_vec![0.0, 0.5, 1.0, 2.0, 3.0];
        let result = subject - other;
        expect!(result).to(be_equal_to(expected));
    }

    #[test]
    fn sub_from_ref() {
        let subject = dense_vec![2.0, 1.5, 1.0, 1.0, 1.0];
        let other = dense_vec![2.0, 1.0, 0.0, -1.0, -2.0];
        let expected = dense_vec![0.0, 0.5, 1.0, 2.0, 3.0];
        let result = (&subject) - other;
        expect!(result).to(be_equal_to(expected));
    }

    #[test]
    fn mul() {
        let subject = dense_vec![0.0, 0.5, 1.0, 2.0, 3.0];
        let other = dense_vec![0.0, 1.0, 2.0, 4.0, 6.0];
        let result = subject.clone() * 2.0;
        expect!(result).to(be_equal_to(other));
    }

    #[test]
    fn mul_from_ref() {
        let subject = dense_vec![0.0, 0.5, 1.0, 2.0, 3.0];
        let other = dense_vec![0.0, 1.0, 2.0, 4.0, 6.0];
        let result = (&subject) * 2.0;
        expect!(result).to(be_equal_to(other));
    }

    #[test]
    fn div() {
        let subject = dense_vec![0.0, 1.0, 2.0, 4.0, 6.0];
        let other = dense_vec![0.0, 0.5, 1.0, 2.0, 3.0];
        let result = subject.clone() / 2.0;
        expect!(result).to(be_equal_to(other));
    }

    #[test]
    fn div_from_ref() {
        let subject = dense_vec![0.0, 1.0, 2.0, 4.0, 6.0];
        let other = dense_vec![0.0, 0.5, 1.0, 2.0, 3.0];
        let result = (&subject) / 2.0;
        expect!(result).to(be_equal_to(other));
    }

    #[test]
    fn display() {
        let v = Vector::from_iter(vec![0.0, 0.25, 0.5, 0.75, 1.0].into_iter());
        expect!(format!("{}", v)).to(be_equal_to("[0, 0.25, 0.5, 0.75, 1]"));
    }

    #[test]
    fn debug() {
        let v = Vector::from_iter(vec![0.0, 0.25, 0.5, 0.75, 1.0].into_iter());
        expect!(format!("{:?}", v)).to(be_equal_to("Vector[0, 0.25, 0.5, 0.75, 1]"));
    }
}
