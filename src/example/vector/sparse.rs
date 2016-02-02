use std::fmt;
use std::slice;
use std::vec;
use std::num::Zero;
use std::ops::{Add, Mul};
use std::cmp::Ordering;
use std::iter::Peekable;

pub use std::iter::FromIterator;

pub use example::Example as ExampleTrait;

#[derive(Clone, PartialEq)]
pub struct Sparse<T: Clone>(Vec<(usize, T)>);

impl<T> Sparse<T>
where T: Clone {
    pub fn new() -> Sparse<T> {
        Sparse(vec![])
    }
}

impl<T> ExampleTrait for Sparse<T>
where T: Clone + Zero + Add<T, Output=T> + Mul<T, Output=T> + Into<f64> {
    fn dot(&self, rhs: &Self) -> f64 {
        self.into_iter().sparse_zip(rhs.into_iter(), |l, r| {
            (l.0).cmp((&r.0))
        }).fold(T::zero(), |sum, (l, r)| {
            if let (Some(&(_, ref l)), Some(&(_, ref r))) = (l, r) {
                sum + (l.clone() * r.clone())
            } else {
                sum
            }
        }).into()
    }
}

impl<T> IntoIterator for Sparse<T>
where T: Clone {
    type Item = (usize, T);
    type IntoIter = SparseIntoIter<T>;
    fn into_iter(self) -> Self::IntoIter {
        SparseIntoIter(self.0.into_iter())
    }
}

impl<'a, T> IntoIterator for &'a Sparse<T>
where T: Clone {
    type Item = &'a (usize, T);
    type IntoIter = SparseIter<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        SparseIter(self.0.iter())
    }
}

pub struct SparseIntoIter<T>(vec::IntoIter<(usize, T)>);

impl<T> Iterator for SparseIntoIter<T> {
    type Item = (usize, T);
    fn next(&mut self) -> Option<Self::Item> {
        self.0.next()
    }
}

pub struct SparseIter<'a, T>(slice::Iter<'a, (usize, T)>) where T: 'a;

impl<'a, T> Iterator for SparseIter<'a, T> {
    type Item = &'a (usize, T);
    fn next(&mut self) -> Option<Self::Item> {
        self.0.next()
    }
}

impl<T> FromIterator<(usize, T)> for Sparse<T>
where T: Clone {
    fn from_iter<I: IntoIterator<Item=(usize, T)>>(iter: I) -> Self {
        let items = iter.into_iter().map(|tuple| tuple.into());
        let mut inner = Vec::from_iter(items);
        inner.sort_by(|&(ref l, _), &(ref r, _)| l.cmp(r));
        Sparse(inner)
    }
}

impl<T> fmt::Debug for Sparse<T>
where T: Clone + fmt::Display {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "Sparse{}", self)
    }
}

impl<T> fmt::Display for Sparse<T>
where T: Clone + fmt::Display {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let mut first = true;
        let _ = write!(f, "[");
        for &(ref index, ref value) in &self.0 {
            try! {
                if !first { write!(f, ", ({}, {})", index, value) }
                else { write!(f, "({}, {})", index, value) }
            }
            first = false;
        }
        let _ = write!(f, "]");
        Ok(())
    }
}

#[must_use = "iterator adaptors are lazy and do nothing unless consumed"]
pub struct SparseZip<L, R, F>
where L: IntoIterator, R: IntoIterator {
    left: Peekable<<L as IntoIterator>::IntoIter>,
    right: Peekable<<R as IntoIterator>::IntoIter>,
    f: F,
}

impl<L, R, F> Iterator for SparseZip<L, R, F>
where L: IntoIterator, R: IntoIterator, F: FnMut(&L::Item, &R::Item) -> Ordering {
    type Item = (Option<L::Item>, Option<R::Item>);
    fn next(&mut self) -> Option<Self::Item> {
        let ordering = match (self.left.peek(), self.right.peek()) {
            (Some(l), Some(r)) => Some((self.f)(l, r)),
            _ => None,
        };
        match ordering {
            Some(Ordering::Less) => {
                Some((self.left.next(), None))
            },
            Some(Ordering::Greater) => {
                Some((None, self.right.next()))
            },
            Some(Ordering::Equal) => {
                Some((self.left.next(), self.right.next()))
            },
            None => None
        }
    }
}

pub trait IntoSparseZip: Iterator + Sized {
    #[inline]
    fn sparse_zip<R, F>(self, rhs: R, f: F) -> SparseZip<Self, R::IntoIter, F>
    where R: Sized + IntoIterator, F: FnMut(&Self::Item, &R::Item) -> Ordering {
        SparseZip {
            left: self.peekable(),
            right: rhs.into_iter().peekable(),
            f: f,
        }
    }
}

impl<I> IntoSparseZip for I where I: Iterator {}

#[cfg(test)]
mod test {
    use expectest::prelude::*;

    use super::*;

    #[test]
    fn from_and_into_iter() {
        let v1 = vec![(0, 0.0), (0, 0.1), (0, 0.2), (0, 0.3), (0, 0.4), (0, 0.5)];
        let v2 = Sparse::from_iter(v1.clone().into_iter());
        let v3: Vec<_> = v2.into_iter().collect();
        expect!(v1).to(be_equal_to(v3));
    }

    #[test]
    fn display() {
        let v = Sparse::from_iter(vec![
            (0, 0.0), (1, 0.25), (2, 0.5), (3, 0.75), (4, 1.0)
        ].into_iter());
        expect!(format!("{}", v)).to(
            be_equal_to("[(0, 0), (1, 0.25), (2, 0.5), (3, 0.75), (4, 1)]")
        );
    }

    #[test]
    fn debug() {
        let v = Sparse::from_iter(vec![
            (0, 0.0), (1, 0.25), (2, 0.5), (3, 0.75), (4, 1.0)
        ].into_iter());
        expect!(format!("{:?}", v)).to(
            be_equal_to("Sparse[(0, 0), (1, 0.25), (2, 0.5), (3, 0.75), (4, 1)]")
        );
    }

    #[test]
    fn dot() {
        let v1 = Sparse::from_iter(vec![
            (0, 9.0), (1, 8.0), (3, 7.0), (4, 6.0), (8, 4.0)
        ].into_iter());
        let v2 = Sparse::from_iter(vec![
            (0, 1.0), (2, 2.0), (3, 3.0), (4, 2.0), (7, 1.0)
        ].into_iter());
        let result = v1.dot(&v2);
        expect!(result).to(be_equal_to((9.0 * 1.0) + (7.0 * 3.0) + (6.0 * 2.0)));
    }
}
