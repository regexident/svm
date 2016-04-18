pub use std::ops::{Deref, DerefMut};
pub use std::cmp::{PartialOrd, Ordering};
pub use std::ops::{Add, AddAssign, Sub, SubAssign, Mul, MulAssign, Div, DivAssign};

#[derive(Clone, PartialEq, Debug)]
pub struct Item<T>(pub (usize, T));

impl<T> From<(usize, T)> for Item<T> {
    fn from(t: (usize, T)) -> Self {
        Item(t)
    }
}

impl<T> Into<(usize, T)> for Item<T> {
    fn into(self) -> (usize, T) {
        self.0
    }
}

impl<T> Deref for Item<T> {
    type Target = (usize, T);

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<T> DerefMut for Item<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl<T, U> Add<U> for Item<T>
    where T: AddAssign<T>,
          U: Clone + Into<T>
{
    type Output = Item<T>;
    fn add(mut self, rhs: U) -> Self::Output {
        self += rhs;
        self
    }
}

impl<'a, T, U> Add<U> for &'a Item<T>
    where T: Clone + AddAssign<T>,
          U: Clone + Into<T>
{
    type Output = Item<T>;
    fn add(self, rhs: U) -> Self::Output {
        self.clone() + rhs
    }
}

impl<T, U> AddAssign<U> for Item<T>
    where T: AddAssign<T>,
          U: Clone + Into<T>
{
    fn add_assign(&mut self, rhs: U) {
        (self.0).1 += rhs.into();
    }
}

impl<T, U> Sub<U> for Item<T>
    where T: SubAssign<T>,
          U: Clone + Into<T>
{
    type Output = Item<T>;
    fn sub(mut self, rhs: U) -> Self::Output {
        self -= rhs;
        self
    }
}

impl<'a, T, U> Sub<U> for &'a Item<T>
    where T: Clone + SubAssign<T>,
          U: Clone + Into<T>
{
    type Output = Item<T>;
    fn sub(self, rhs: U) -> Self::Output {
        self.clone() - rhs
    }
}

impl<T, U> SubAssign<U> for Item<T>
    where T: SubAssign<T>,
          U: Clone + Into<T>
{
    fn sub_assign(&mut self, rhs: U) {
        (self.0).1 -= rhs.into();
    }
}

impl<T, U> Mul<U> for Item<T>
    where T: MulAssign<T>,
          U: Clone + Into<T>
{
    type Output = Item<T>;
    fn mul(mut self, rhs: U) -> Self::Output {
        self *= rhs;
        self
    }
}

impl<'a, T, U> Mul<U> for &'a Item<T>
    where T: Clone + MulAssign<T>,
          U: Clone + Into<T>
{
    type Output = Item<T>;
    fn mul(self, rhs: U) -> Self::Output {
        self.clone() * rhs
    }
}

impl<T, U> MulAssign<U> for Item<T>
    where T: MulAssign<T>,
          U: Clone + Into<T>
{
    fn mul_assign(&mut self, rhs: U) {
        (self.0).1 *= rhs.into();
    }
}

impl<T, U> Div<U> for Item<T>
    where T: DivAssign<T>,
          U: Clone + Into<T>
{
    type Output = Item<T>;
    fn div(mut self, rhs: U) -> Self::Output {
        self /= rhs;
        self
    }
}

impl<'a, T, U> Div<U> for &'a Item<T>
    where T: Clone + DivAssign<T>,
          U: Clone + Into<T>
{
    type Output = Item<T>;
    fn div(self, rhs: U) -> Self::Output {
        self.clone() / rhs
    }
}

impl<T, U> DivAssign<U> for Item<T>
    where T: DivAssign<T>,
          U: Clone + Into<T>
{
    fn div_assign(&mut self, rhs: U) {
        (self.0).1 /= rhs.into();
    }
}

#[cfg(test)]
mod test {
    use expectest::prelude::*;

    use super::*;

    #[test]
    fn add() {
        let result = Item((0, 42)) + 2;
        expect!(result.0).to(be_equal_to((0, 44)));
    }

    #[test]
    fn add_from_ref() {
        let result = (&Item((0, 42))) + 2;
        expect!(result.0).to(be_equal_to((0, 44)));
    }

    #[test]
    fn sub() {
        let result = Item((0, 42)) - 2;
        expect!(result.0).to(be_equal_to((0, 40)));
    }

    #[test]
    fn sub_from_ref() {
        let result = (&Item((0, 42))) - 2;
        expect!(result.0).to(be_equal_to((0, 40)));
    }

    #[test]
    fn mul() {
        let result = Item((0, 42)) * 2;
        expect!(result.0).to(be_equal_to((0, 84)));
    }

    #[test]
    fn mul_from_ref() {
        let result = (&Item((0, 42))) * 2;
        expect!(result.0).to(be_equal_to((0, 84)));
    }

    #[test]
    fn div() {
        let result = Item((0, 42)) / 2;
        expect!(result.0).to(be_equal_to((0, 21)));
    }

    #[test]
    fn div_from_ref() {
        let result = (&Item((0, 42))) / 2;
        expect!(result.0).to(be_equal_to((0, 21)));
    }
}
