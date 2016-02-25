pub mod item;

use std::fmt;
use std::num::Zero;

pub use std::ops::{Add, Sub, Mul, Div};
pub use std::iter::{IntoIterator, FromIterator};

pub use example::vector::nonlinear::Dot;
pub use example::vector::linear::AddScaled;
pub use example::Trait as ExampleTrait;
pub use example::vector::Trait as VectorExampleTrait;

pub use example::vector::sparse::item::Item;
pub use ordered_iter::OrderedMapIterator;

#[macro_export]
macro_rules! sparse_vec {
    ($(($i:expr, $v:expr)),*) => {
        Vector::from_iter(vec![$(($i, $v)),*])
    };
    ($(($i:expr, $v:expr),)*) => {
        Vector::from_iter(vec![$(($i, $v),),*])
    };
}

/// A sparse vector representation with efficient iteration.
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
    // type Values = IntoIter<T>;
    // fn values(self) -> Self::Values {
    //     self.into_iter()
    // }
}

impl<'a, T> ExampleTrait for &'a Vector<T> where T: Clone
{}

impl<'a, T> VectorExampleTrait for &'a Vector<T> where T: Clone
{
    // type Values = Iter<'a, T>;
    // fn values(self) -> Self::Values {
    //     self.into_iter()
    // }
}

impl<T> FromIterator<(usize, T)> for Vector<T> {
    fn from_iter<I: IntoIterator<Item = (usize, T)>>(iter: I) -> Self {
        let items = iter.into_iter().map(Item);
        Vector::new(items.collect())
    }
}

impl<T> IntoIterator for Vector<T> {
    type Item = (usize, T);
    type IntoIter = IntoIter<T>;
    fn into_iter(self) -> Self::IntoIter {
        IntoIter(self.0.into_iter())
    }
}

impl<'a, T> IntoIterator for &'a Vector<T> {
    type Item = (usize, &'a T);
    type IntoIter = Iter<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        Iter(self.0.iter())
    }
}

impl<T, U, I> Dot<I> for Vector<T>
    where T: Into<f64>,
          U: Into<f64>,
          I: OrderedMapIterator<Key = usize, Val = U>
{
    type Output = f64;
    fn dot(self, rhs: I) -> Self::Output {
        self.into_iter()
            .inner_join_map(rhs.into_iter())
            .fold(0.0f64,
                  |sum, (_, (lhs, rhs))| sum + (lhs.into() * rhs.into()))
            .into()
    }
}

impl<'a, 'b, T, U, I> Dot<I> for &'a Vector<T>
    where T: Clone + Into<f64>,
          U: 'b + Clone + Into<f64>,
          I: 'b + OrderedMapIterator<Key = usize, Val = &'b U>
{
    type Output = f64;
    fn dot(self, rhs: I) -> Self::Output {
        self.into_iter()
            .inner_join_map(rhs)
            .fold(0.0f64,
                  |sum, (_, (lhs, rhs))| sum + (lhs.clone().into() * rhs.clone().into()))
            .into()
    }
}

impl<T, U> AddScaled<Vector<U>, f64> for Vector<T>
    where T: Clone + Zero + PartialEq + Add<T, Output = T> + From<f64>,
          U: Clone + Into<f64>
{
    type Output = Vector<T>;
    fn add_scaled(self, rhs: Vector<U>, scale: f64) -> Self::Output {
        let zero = T::zero();
        let outer_join = self.into_iter().outer_join(rhs.into_iter());
        Vector::from_iter(outer_join.filter_map(|(index, (lhs, rhs))| {
            let value = match (lhs, rhs) {
                (Some(l), Some(r)) => l + (r.into() * scale).into(),
                (Some(l), None) => l,
                (None, Some(r)) => (r.into() * scale).into(),
                _ => unreachable!(),
            };
            if value != zero {
                Some((index, value))
            } else {
                None
            }
        }))
    }
}

impl<'a, T, U> AddScaled<Vector<U>, f64> for &'a Vector<T>
    where T: Clone + Zero + PartialEq + Add<T, Output = T> + From<f64>,
          U: Clone + Into<f64>
{
    type Output = Vector<T>;
    fn add_scaled(self, rhs: Vector<U>, scale: f64) -> Self::Output {
        self.clone().add_scaled(rhs, scale)
    }
}

impl<T, U> Add<Vector<U>> for Vector<T>
    where T: Clone + Zero + PartialEq + Add<T, Output = T>,
          U: Clone + Into<T>
{
    type Output = Vector<T>;
    fn add(self, rhs: Vector<U>) -> Self::Output {
        let zero = T::zero();
        let outer_join = self.into_iter().outer_join(rhs.into_iter());
        Vector::from_iter(outer_join.filter_map(|(index, (lhs, rhs))| {
            let value = match (lhs, rhs) {
                (Some(l), Some(r)) => l + r.into(),
                (Some(l), None) => l,
                (None, Some(r)) => r.into(),
                _ => unreachable!(),
            };
            if value != zero {
                Some((index, value))
            } else {
                None
            }
        }))
    }
}

impl<'a, T, U> Add<Vector<U>> for &'a Vector<T>
    where T: Clone + Zero + PartialEq + Add<T, Output = T>,
          U: Clone + Into<T>
{
    type Output = Vector<T>;
    fn add(self, rhs: Vector<U>) -> Self::Output {
        self.clone() + rhs
    }
}

impl<T, U> Sub<Vector<U>> for Vector<T>
    where T: Clone + Zero + PartialEq + Sub<T, Output = T>,
          U: Clone + Into<T>
{
    type Output = Vector<T>;
    fn sub(self, rhs: Vector<U>) -> Self::Output {
        let zero = T::zero();
        let outer_join = self.into_iter().outer_join(rhs.into_iter());
        Vector::from_iter(outer_join.filter_map(|(index, (lhs, rhs))| {
            let value = match (lhs, rhs) {
                (Some(l), Some(r)) => l - r.into(),
                (Some(l), None) => l,
                (None, Some(r)) => r.into(),
                _ => unreachable!(),
            };
            if value != zero {
                Some((index, value))
            } else {
                None
            }
        }))
    }
}

impl<'a, T, U> Sub<Vector<U>> for &'a Vector<T>
    where T: Clone + Zero + PartialEq + Sub<T, Output = T>,
          U: Clone + Into<T>
{
    type Output = Vector<T>;
    fn sub(self, rhs: Vector<U>) -> Self::Output {
        self.clone() - rhs
    }
}

impl<T, U> Mul<U> for Vector<T>
    where T: Clone + Zero + PartialEq + Mul<T, Output = T>,
          U: Clone + Into<T>
{
    type Output = Vector<T>;
    fn mul(self, rhs: U) -> Self::Output {
        let zero = T::zero();
        let rhs_as_t = rhs.into();
        Vector::from_iter(self.into_iter().filter_map(|(index, value)| {
            let new_value = value * rhs_as_t.clone();
            if new_value != zero {
                Some((index, new_value))
            } else {
                None
            }
        }))
    }
}

impl<'a, T, U> Mul<U> for &'a Vector<T>
    where T: Clone + Zero + PartialEq + Mul<T, Output = T>,
          U: Clone + Into<T>
{
    type Output = Vector<T>;
    fn mul(self, rhs: U) -> Self::Output {
        self.clone() * rhs
    }
}

impl<T, U> Div<U> for Vector<T>
    where T: Clone + Zero + PartialEq + Div<T, Output = T>,
          U: Clone + Into<T>
{
    type Output = Vector<T>;
    fn div(self, rhs: U) -> Self::Output {
        let zero = T::zero();
        let rhs_as_t = rhs.into();
        Vector::from_iter(self.into_iter().filter_map(|(index, value)| {
            let new_value = value / rhs_as_t.clone();
            if new_value != zero {
                Some((index, new_value))
            } else {
                None
            }
        }))
    }
}

impl<'a, T, U> Div<U> for &'a Vector<T>
    where T: Clone + Zero + PartialEq + Div<T, Output = T>,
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
        for (index, value) in self.into_iter() {
            try! {
                if !first { write!(f, ", ({}, {})", index, value.clone()) }
                else { write!(f, "({}, {})", index, value.clone()) }
            }
            first = false;
        }
        let _ = write!(f, "]");
        Ok(())
    }
}

pub struct IntoIter<T>(<Vec<Item<T>> as IntoIterator>::IntoIter);

impl<T> Iterator for IntoIter<T> {
    type Item = (usize, T);
    fn next(&mut self) -> Option<Self::Item> {
        self.0.next().map(|i| i.0)
    }
}

impl<T> OrderedMapIterator for IntoIter<T> {
    type Key = usize;
    type Val = T;
}

pub struct Iter<'a, T>(<&'a [Item<T>] as IntoIterator>::IntoIter) where T: 'a;

impl<'a, T> Iterator for Iter<'a, T> {
    type Item = (usize, &'a T);
    fn next(&mut self) -> Option<Self::Item> {
        self.0.next().map(|&Item((ref i, ref v))| (i.clone(), v))
    }
}

impl<'a, T> OrderedMapIterator for Iter<'a, T> {
    type Key = usize;
    type Val = &'a T;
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
    fn sparse_vec() {
        let values = vec![(0, 5.0)];
        let items: Vec<_> = itemize!(values.clone());
        let subject = sparse_vec![(0, 5.0)];
        expect!(subject.0).to(be_equal_to(items));
    }

    #[test]
    fn new() {
        let items: Vec<_> = itemize!(vec![(0, 5.0)]);
        let subject = Vector::new(items.clone());
        expect!(subject.0).to(be_equal_to(items));
    }

    #[test]
    fn from_iter() {
        let values = vec![(0, 0.1), (1, 0.2), (2, 0.3), (4, 0.4), (5, 0.5)];
        let items: Vec<_> = itemize!(values.clone());
        let subject = Vector::from_iter(values.clone());
        expect!(subject.0).to(be_equal_to(items));
    }

    #[test]
    fn into_iter() {
        let values = vec![(0, 0.1), (1, 0.2), (2, 0.3), (4, 0.4), (5, 0.5)];
        let subject = Vector::from_iter(values.clone());
        let output: Vec<_> = subject.into_iter().collect();
        expect!(output).to(be_equal_to(values));
    }

    #[test]
    fn dot() {
        let subject = sparse_vec![(0, 0.2), (1, 0.5), (2, 1.0), (4, 2.0), (5, 4.0)];
        let other = sparse_vec![(1, 0.1), (2, 0.2), (3, 0.3), (5, 0.4), (6, 0.5)];
        let dot = subject.dot(other.into_iter());
        expect!(dot).to(be_close_to(1.85));
    }

    #[test]
    fn dot_from_ref() {
        let subject = sparse_vec![(0, 0.2), (1, 0.5), (2, 1.0), (4, 2.0), (5, 4.0)];
        let other = sparse_vec![(1, 0.1), (2, 0.2), (3, 0.3), (5, 0.4), (6, 0.5)];
        let dot = (&subject).dot((&other).into_iter());
        expect!(dot).to(be_close_to(1.85));
    }

    #[test]
    fn add_scaled() {
        let subject = sparse_vec![(0, 0.2), (1, 0.5), (2, 1.0), (4, 2.0), (5, 4.0)];
        let other = sparse_vec![(1, 0.1), (2, 0.2), (3, 0.3), (5, 0.4)];
        let expected = sparse_vec![(0, 0.2), (1, 0.7), (2, 1.4), (3, 0.6), (4, 2.0), (5, 4.8)];
        let result = subject.add_scaled(other, 2.0);
        expect!(result).to(be_equal_to(expected));
    }

    #[test]
    fn add_scaled_from_ref() {
        let subject = sparse_vec![(0, 0.2), (1, 0.5), (2, 1.0), (4, 2.0), (5, 4.0)];
        let other = sparse_vec![(1, 0.1), (2, 0.2), (3, 0.3), (5, 0.4)];
        let expected = sparse_vec![(0, 0.2), (1, 0.7), (2, 1.4), (3, 0.6), (4, 2.0), (5, 4.8)];
        let result = (&subject).add_scaled(other, 2.0);
        expect!(result).to(be_equal_to(expected));
    }

    #[test]
    fn add() {
        let subject = sparse_vec![(0, 0.2), (1, 0.5), (2, 1.0), (4, 2.0), (5, 4.0)];
        let other = sparse_vec![(1, 0.1), (2, 0.2), (3, 0.3), (5, 0.4)];
        let expected = sparse_vec![(0, 0.2), (1, 0.6), (2, 1.2), (3, 0.3), (4, 2.0), (5, 4.4)];
        let result = subject + other;
        expect!(result).to(be_equal_to(expected));
    }

    #[test]
    fn add_from_ref() {
        let subject = sparse_vec![(0, 0.2), (1, 0.5), (2, 1.0), (4, 2.0), (5, 4.0)];
        let other = sparse_vec![(1, 0.1), (2, 0.2), (3, 0.3), (5, 0.4)];
        let expected = sparse_vec![(0, 0.2), (1, 0.6), (2, 1.2), (3, 0.3), (4, 2.0), (5, 4.4)];
        let result = (&subject) + other;
        expect!(result).to(be_equal_to(expected));
    }

    #[test]
    fn sub() {
        let subject = sparse_vec![(0, 0.2), (1, 0.6), (2, 1.2), (3, 0.3), (4, 2.0), (5, 4.4)];
        let other = sparse_vec![(1, 0.1), (2, 0.2), (3, 0.3), (5, 0.4)];
        let expected = sparse_vec![(0, 0.2), (1, 0.5), (2, 1.0), (4, 2.0), (5, 4.0)];
        let result = subject - other;
        expect!(result).to(be_equal_to(expected));
    }

    #[test]
    fn sub_from_ref() {
        let subject = sparse_vec![(0, 0.2), (1, 0.6), (2, 1.2), (3, 0.3), (4, 2.0), (5, 4.4)];
        let other = sparse_vec![(1, 0.1), (2, 0.2), (3, 0.3), (5, 0.4)];
        let expected = sparse_vec![(0, 0.2), (1, 0.5), (2, 1.0), (4, 2.0), (5, 4.0)];
        let result = (&subject) - other;
        expect!(result).to(be_equal_to(expected));
    }

    #[test]
    fn mul() {
        let subject = sparse_vec![(0, 0.2), (1, 0.5), (2, 1.0), (4, 2.0), (5, 4.0)];
        let expected = sparse_vec![(0, 0.4), (1, 1.0), (2, 2.0), (4, 4.0), (5, 8.0)];
        let result = subject * 2.0;
        expect!(result).to(be_equal_to(expected));
    }

    #[test]
    fn mul_from_ref() {
        let subject = sparse_vec![(0, 0.2), (1, 0.5), (2, 1.0), (4, 2.0), (5, 4.0)];
        let expected = sparse_vec![(0, 0.4), (1, 1.0), (2, 2.0), (4, 4.0), (5, 8.0)];
        let result = (&subject) * 2.0;
        expect!(result).to(be_equal_to(expected));
    }

    #[test]
    fn div() {
        let subject = sparse_vec![(0, 0.4), (1, 1.0), (2, 2.0), (4, 4.0), (5, 8.0)];
        let expected = sparse_vec![(0, 0.2), (1, 0.5), (2, 1.0), (4, 2.0), (5, 4.0)];
        let result = subject.clone() / 2.0;
        expect!(result).to(be_equal_to(expected));
    }

    #[test]
    fn div_from_ref() {
        let subject = sparse_vec![(0, 0.4), (1, 1.0), (2, 2.0), (4, 4.0), (5, 8.0)];
        let expected = sparse_vec![(0, 0.2), (1, 0.5), (2, 1.0), (4, 2.0), (5, 4.0)];
        let result = (&subject) / 2.0;
        expect!(result).to(be_equal_to(expected));
    }

    #[test]
    fn display() {
        let v = sparse_vec![(0, 0.2), (1, 0.5), (2, 1.0), (4, 2.0)];
        expect!(format!("{}", v)).to(be_equal_to("[(0, 0.2), (1, 0.5), (2, 1), (4, 2)]"));
    }

    #[test]
    fn debug() {
        let v = sparse_vec![(0, 0.2), (1, 0.5), (2, 1.0), (4, 2.0)];
        expect!(format!("{:?}", v)).to(be_equal_to("Vector[(0, 0.2), (1, 0.5), (2, 1), (4, 2)]"));
    }
}
