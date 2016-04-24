use std::fmt;
pub use std::ops::{Add, AddAssign, Sub, SubAssign, Mul, MulAssign, Div, DivAssign};
pub use std::iter::{IntoIterator, FromIterator, Enumerate};
pub use std::cmp::max;

pub use example::Trait as ExampleTrait;
pub use example::linear::Trait as LinearExampleTrait;
pub use weights::Trait as LinearExampleWeightsTrait;
pub use example::nonlinear::Trait as NonLinearExampleTrait;
pub use vector::Trait as VectorTrait;
pub use vector::{Dot, AddScaled, AddAssignScaled};

#[macro_export]
macro_rules! dense_vec {
    ($elem:expr; $n:expr) => {
        Example::from_iter(vec![$elem; $n])
    };
    ($($x:expr),*) => {
        Example::from_iter(vec![$($x),*])
    };
    ($($x:expr,)*) => {
        Example::from_iter(vec![$($x,),*])
    };
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Item<T>(pub T);

/// A dense vector representation with efficient iteration.
#[derive(Clone, PartialEq)]
pub struct Example<T>(Vec<Item<T>>);

impl<T> Example<T> {
    #[inline]
    pub fn new(items: Vec<Item<T>>) -> Example<T> {
        Example(items)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn resize_if_necessary(&mut self, min_len: usize)
        where T: Clone + Default
    {
        let size = max(self.len(), min_len);
        self.0.resize(size, Item(T::default()));
    }
}

impl<T> ExampleTrait for Example<T> where T: Clone {}

impl<T> VectorTrait for Example<T>
    where T: Clone + AddAssign<T> + From<f64> + Into<f64> + Default
{
}

impl<T> LinearExampleTrait for Example<T>
    where T: Clone + Add<T, Output = T> + Into<f64>
{
    type Weights = Example<f64>;
}

impl<T> NonLinearExampleTrait for Example<T> where T: Clone {}

impl<'a, T> ExampleTrait for &'a Example<T> where T: Clone {}

impl<'a, T> NonLinearExampleTrait for &'a Example<T> where T: Clone {}

impl<T> Default for Example<T> {
    fn default() -> Self {
        Self::new(vec![])
    }
}

impl<T> FromIterator<T> for Example<T>
    where T: Clone
{
    #[inline]
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        let items = iter.into_iter().map(Item);
        Example::new(items.collect())
    }
}

impl<T> IntoIterator for Example<T> {
    type Item = T;
    type IntoIter = IntoIter<T>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        IntoIter(self.0.into_iter())
    }
}

impl<'a, T> IntoIterator for &'a Example<T>
    where T: Clone
{
    type Item = T;
    type IntoIter = Iter<'a, T>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        Iter(self.0.iter())
    }
}

impl<'b, T, U> Dot<&'b Example<U>> for Example<T>
    where T: Clone + Into<f64>,
          U: Clone + Into<f64>
{
    #[inline]
    #[cfg_attr(rustfmt, rustfmt_skip)]
    fn dot(&self, rhs: &'b Example<U>) -> f64 {
        self.dot(rhs.into_iter().map(|v| v.clone()))
    }
}

impl<T, U, I> Dot<I> for Example<T>
    where T: Clone + Into<f64>,
          U: Into<f64>,
          I: Iterator<Item=U>
{
    #[inline]
    #[cfg_attr(rustfmt, rustfmt_skip)]
    fn dot(&self, rhs: I) -> f64 {
        self.into_iter().zip(rhs).fold(0.0f64, |sum, (lhs, rhs)| {
            sum + (lhs.clone().into() * rhs.into())
        }).into()
    }
}

impl<'b, T, U> AddScaled<&'b Example<U>, f64> for Example<T>
    where T: Clone + Default + AddAssign<T> + From<f64>,
          U: Clone + Into<f64>
{
    type Output = Example<T>;

    #[inline]
    fn add_scaled(mut self, rhs: &'b Example<U>, scale: f64) -> Self::Output {
        let mapped_rhs = rhs.into_iter().map(|v| v.clone());
        self.add_assign_scaled(mapped_rhs, scale);
        self
    }
}

impl<'a, 'b, T, U> AddScaled<&'b Example<U>, f64> for &'a Example<T>
    where T: Clone + Default + AddAssign<T> + From<f64>,
          U: Clone + Into<f64>
{
    type Output = Example<T>;

    #[inline]
    fn add_scaled(self, rhs: &'b Example<U>, scale: f64) -> Self::Output {
        self.clone().add_scaled(rhs, scale)
    }
}

impl<'a, T, U> AddAssignScaled<&'a Example<U>> for Example<T>
    where T: Clone + Default + AddAssign<T> + From<f64>,
          U: Clone + Into<f64>
{
    #[inline]
    fn add_assign_scaled(&mut self, rhs: &'a Example<U>, scale: f64) {
        let iter = rhs.into_iter().map(|v| v.clone());
        self.add_assign_scaled(iter, scale)
    }
}

impl<T, U, I> AddAssignScaled<I, f64> for Example<T>
    where T: Clone + Default + AddAssign<T> + From<f64>,
          U: Into<f64>,
          I: ExactSizeIterator<Item=U> {
    #[inline]
    fn add_assign_scaled(&mut self, rhs: I, scale: f64) {
        self.resize_if_necessary(rhs.len());
        for (l, r) in self.0.iter_mut().zip(rhs) {
            let scaled: T = (r.into() * scale).into();
            l.0 += scaled;
        }
    }
}

impl<'b, T, U> Add<&'b Example<U>> for Example<T>
    where T: Clone + Default + AddAssign<T>,
          U: Clone + Into<T>
{
    type Output = Example<T>;

    #[inline]
    fn add(mut self, rhs: &'b Example<U>) -> Self::Output {
        self += rhs;
        self
    }
}

impl<'a, 'b, T, U> Add<&'b Example<U>> for &'a Example<T>
    where T: Clone + Default + AddAssign<T>,
          U: Clone + Into<T>
{
    type Output = Example<T>;

    #[inline]
    fn add(self, rhs: &'b Example<U>) -> Self::Output {
        self.clone() + rhs
    }
}

impl<'a, T, U> AddAssign<&'a Example<U>> for Example<T>
    where T: Clone + Default + AddAssign<T>,
          U: Clone + Into<T>
{
    #[inline]
    fn add_assign(&mut self, rhs: &'a Example<U>) {
        let iter = rhs.into_iter().map(|v| v.clone());
        self.add_assign(iter)
    }
}

impl<T, U, I> AddAssign<I> for Example<T>
    where T: Clone + Default + AddAssign<T>,
          U: Into<T>,
          I: ExactSizeIterator<Item=U>
{
    #[inline]
    fn add_assign(&mut self, rhs: I) {
        self.resize_if_necessary(rhs.len());
        for (lhs, rhs) in self.0.iter_mut().zip(rhs) {
            lhs.0 += rhs.into();
        }
    }
}

impl<'b, T, U> Sub<&'b Example<U>> for Example<T>
    where T: Clone + Default + SubAssign<T>,
          U: Clone + Into<T>
{
    type Output = Example<T>;
    #[inline]
    fn sub(mut self, rhs: &'b Example<U>) -> Self::Output {
        self -= rhs;
        self
    }
}

impl<'a, 'b, T, U> Sub<&'b Example<U>> for &'a Example<T>
    where T: Clone + Default + SubAssign<T>,
          U: Clone + Into<T>
{
    type Output = Example<T>;
    #[inline]
    fn sub(self, rhs: &'b Example<U>) -> Self::Output {
        self.clone() - rhs
    }
}

impl<'a, T, U> SubAssign<&'a Example<U>> for Example<T>
    where T: Clone + Default + SubAssign<T>,
          U: Clone + Into<T>
{
    #[inline]
    fn sub_assign(&mut self, rhs: &'a Example<U>) {
        let iter = rhs.into_iter().map(|v| v.clone());
        self.sub_assign(iter)
    }
}

impl<T, U, I> SubAssign<I> for Example<T>
    where T: Clone + Default + SubAssign<T>,
          U: Into<T>,
          I: ExactSizeIterator<Item=U>
{
    #[inline]
    fn sub_assign(&mut self, rhs: I) {
        self.resize_if_necessary(rhs.len());
        for (lhs, rhs) in self.0.iter_mut().zip(rhs) {
            lhs.0 -= rhs.into();
        }
    }
}

impl<T, U> Mul<U> for Example<T>
    where T: Clone + Default + MulAssign<T>,
          U: Into<T>
{
    type Output = Example<T>;
    #[inline]
    fn mul(mut self, rhs: U) -> Self::Output {
        self *= rhs;
        self
    }
}

impl<'a, T, U> Mul<U> for &'a Example<T>
    where T: Clone + Default + MulAssign<T>,
          U: Into<T>
{
    type Output = Example<T>;
    #[inline]
    fn mul(self, rhs: U) -> Self::Output {
        self.clone() * rhs
    }
}

impl<'a, T, U> MulAssign<U> for Example<T>
    where T: Clone + Default + MulAssign<T>,
          U: Into<T>
{
    #[inline]
    fn mul_assign(&mut self, rhs: U) {
        let into: T = rhs.into();
        for lhs in &mut self.0 {
            lhs.0 *= into.clone();
        }
    }
}

impl<T, U> Div<U> for Example<T>
    where T: Clone + Default + DivAssign<T>,
          U: Into<T>
{
    type Output = Example<T>;

    #[inline]
    fn div(mut self, rhs: U) -> Self::Output {
        self /= rhs;
        self
    }
}

impl<'a, T, U> Div<U> for &'a Example<T>
    where T: Clone + Default + DivAssign<T>,
          U: Into<T>
{
    type Output = Example<T>;

    #[inline]
    fn div(self, rhs: U) -> Self::Output {
        self.clone() / rhs
    }
}

impl<'a, T, U> DivAssign<U> for Example<T>
    where T: Clone + Default + DivAssign<T>,
          U: Into<T>
{
    #[inline]
    fn div_assign(&mut self, rhs: U) {
        let into: T = rhs.into();
        for lhs in &mut self.0 {
            lhs.0 /= into.clone();
        }
    }
}

impl<T> fmt::Debug for Example<T>
    where T: Clone + fmt::Debug
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let _ = write!(f, "[");
        for (index, item) in self.into_iter().enumerate() {
            try! {
                if index > 0 { write!(f, ", {:?}", item) }
                else { write!(f, "{:?}", item) }
            }
        }
        let _ = write!(f, "]");
        Ok(())
    }
}

pub struct IntoIter<T>(<Vec<Item<T>> as IntoIterator>::IntoIter);

impl<T> Iterator for IntoIter<T> {
    type Item = T;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.0.next().map(|i| i.0)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.0.size_hint()
    }
}

impl<T> ExactSizeIterator for IntoIter<T> {
    fn len(&self) -> usize {
        self.0.len()
    }
}

pub struct Iter<'a, T>(<&'a [Item<T>] as IntoIterator>::IntoIter) where T: 'a;

impl<'a, T> Iterator for Iter<'a, T>
    where T: Clone
{
    type Item = T;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.0.next().map(|i| i.0.clone())
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.0.size_hint()
    }
}

impl<'a, T> ExactSizeIterator for Iter<'a, T>
    where T: Clone
{
    fn len(&self) -> usize {
        self.0.len()
    }
}

impl<T> LinearExampleWeightsTrait<Example<T>> for Example<f64>
    where T: Clone + Add<T, Output = T> + Into<f64>
{
    #[inline]
    fn new() -> Self {
        Self::new(vec![])
    }

    #[inline]
    fn apply_example(self, example: &Example<T>, factor: f64) -> Self {
        self.add_scaled(example, factor)
    }

    #[inline]
    fn apply_gradient(self, gradient: &Self) -> Self {
        self.add(gradient)
    }

    #[inline]
    fn margin(&self, rhs: &Example<T>) -> f64 {
        self.dot(rhs)
    }

    #[inline]
    fn squared_magnitude(&self) -> f64 {
        self.dot(self)
    }
}

#[cfg(test)]
mod test {
    use expectest::prelude::*;

    use super::*;

    macro_rules! itemize {
        ($vec:expr) => {
            $vec.into_iter().map(|v| Item(v)).collect()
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
        let subject = Example::new(items.clone());
        expect!(subject.0).to(be_equal_to(items));
    }

    #[test]
    fn from_iter() {
        let values = vec![0.1, 0.2, 0.3, 0.4, 0.5];
        let items: Vec<_> = itemize!(values.clone());
        let subject = Example::from_iter(values.clone());
        expect!(subject.0).to(be_equal_to(items));
    }

    #[test]
    fn into_iter() {
        let values = vec![0.1, 0.2, 0.3, 0.4, 0.5];
        let subject = Example::from_iter(values.clone());
        let output: Vec<_> = subject.into_iter().collect();
        expect!(output).to(be_equal_to(values));
    }

    #[test]
    fn dot() {
        let subject = dense_vec![0.0, 0.5, 1.0, 2.0, 4.0];
        let other = dense_vec![0.1, 0.2, 0.3, 0.4, 0.0];
        let dot = subject.dot(&other);
        expect!(dot).to(be_close_to(1.2));
    }

    #[test]
    fn add_scaled() {
        let subject = dense_vec![0.0, 0.5, 1.0, 2.0, 3.0];
        let other = dense_vec![2.0, 1.0, 0.0, -1.0, -2.0];
        let expected = dense_vec![4.0, 2.5, 1.0, 0.0, -1.0];
        let result = subject.add_scaled(&other, 2.0);
        expect!(result).to(be_equal_to(expected));
    }

    #[test]
    fn add_scaled_from_ref() {
        let subject = dense_vec![0.0, 0.5, 1.0, 2.0, 3.0];
        let other = dense_vec![2.0, 1.0, 0.0, -1.0, -2.0];
        let expected = dense_vec![4.0, 2.5, 1.0, 0.0, -1.0];
        let result = (&subject).add_scaled(&other, 2.0);
        expect!(result).to(be_equal_to(expected));
    }

    #[test]
    fn add_assign_scaled() {
        let subject = dense_vec![0.0, 0.5, 1.0, 2.0, 3.0];
        let other = dense_vec![2.0, 1.0, 0.0, -1.0, -2.0];
        let expected = dense_vec![4.0, 2.5, 1.0, 0.0, -1.0];
        let mut result = subject;
        result.add_assign_scaled(&other, 2.0);
        expect!(result).to(be_equal_to(expected));
    }

    #[test]
    fn add() {
        let subject = dense_vec![0.0, 0.5, 1.0, 2.0, 3.0];
        let other = dense_vec![2.0, 1.0, 0.0, -1.0, -2.0];
        let expected = dense_vec![2.0, 1.5, 1.0, 1.0, 1.0];
        let result = subject + &other;
        expect!(result).to(be_equal_to(expected));
    }

    #[test]
    fn add_from_ref() {
        let subject = dense_vec![0.0, 0.5, 1.0, 2.0, 3.0];
        let other = dense_vec![2.0, 1.0, 0.0, -1.0, -2.0];
        let expected = dense_vec![2.0, 1.5, 1.0, 1.0, 1.0];
        let result = (&subject) + &other;
        expect!(result).to(be_equal_to(expected));
    }

    #[test]
    fn add_assign() {
        let subject = dense_vec![0.0, 0.5, 1.0, 2.0, 3.0];
        let other = dense_vec![2.0, 1.0, 0.0, -1.0, -2.0];
        let expected = dense_vec![2.0, 1.5, 1.0, 1.0, 1.0];
        let mut result = subject;
        result += &other;
        expect!(result).to(be_equal_to(expected));
    }

    #[test]
    fn sub() {
        let subject = dense_vec![2.0, 1.5, 1.0, 1.0, 1.0];
        let other = dense_vec![2.0, 1.0, 0.0, -1.0, -2.0];
        let expected = dense_vec![0.0, 0.5, 1.0, 2.0, 3.0];
        let result = subject - &other;
        expect!(result).to(be_equal_to(expected));
    }

    #[test]
    fn sub_from_ref() {
        let subject = dense_vec![2.0, 1.5, 1.0, 1.0, 1.0];
        let other = dense_vec![2.0, 1.0, 0.0, -1.0, -2.0];
        let expected = dense_vec![0.0, 0.5, 1.0, 2.0, 3.0];
        let result = (&subject) - &other;
        expect!(result).to(be_equal_to(expected));
    }

    #[test]
    fn sub_assign() {
        let subject = dense_vec![2.0, 1.5, 1.0, 1.0, 1.0];
        let other = dense_vec![2.0, 1.0, 0.0, -1.0, -2.0];
        let expected = dense_vec![0.0, 0.5, 1.0, 2.0, 3.0];
        let mut result = subject;
        result -= &other;
        expect!(result).to(be_equal_to(expected));
    }

    #[test]
    fn mul() {
        let subject = dense_vec![0.0, 0.5, 1.0, 2.0, 3.0];
        let other = dense_vec![0.0, 1.0, 2.0, 4.0, 6.0];
        let result = subject * 2.0;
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
    fn mul_assign() {
        let subject = dense_vec![0.0, 0.5, 1.0, 2.0, 3.0];
        let other = dense_vec![0.0, 1.0, 2.0, 4.0, 6.0];
        let mut result = subject;
        result *= 2.0;
        expect!(result).to(be_equal_to(other));
    }

    #[test]
    fn div() {
        let subject = dense_vec![0.0, 1.0, 2.0, 4.0, 6.0];
        let other = dense_vec![0.0, 0.5, 1.0, 2.0, 3.0];
        let result = subject / 2.0;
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
    fn div_assign() {
        let subject = dense_vec![0.0, 1.0, 2.0, 4.0, 6.0];
        let other = dense_vec![0.0, 0.5, 1.0, 2.0, 3.0];
        let mut result = subject;
        result /= 2.0;
        expect!(result).to(be_equal_to(other));
    }

    #[test]
    fn debug() {
        let v = Example::from_iter(vec![0.0, 0.25, 0.5, 0.75, 1.0].into_iter());
        expect!(format!("{:?}", v)).to(be_equal_to("[0, 0.25, 0.5, 0.75, 1]"));
    }
}
