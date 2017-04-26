// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Labels for hierarchical multi-class classification.

use std::hash::Hash;
use std::ops::Not;

use label::binary::Trait as BinaryLabelTrait;
use label::multi::Trait as MultiLabelTrait;

/// A trait for hierarchical multi-class training labels.
pub trait Trait: BinaryLabelTrait {
    /// Returns `true` iff `self` is the parent of `rhs`, otherwise `false`.
    fn is_parent_of(&self, rhs: &Self) -> bool;
    /// Returns `true` iff `self` is a child of `rhs`, otherwise `false`.
    fn is_child_of(&self, rhs: &Self) -> bool;

    /// Returns the parent of `self`.
    fn parent(&self) -> Option<Self>;
    /// Returns the common parent of `self` and `rhs`, or `None` if unrelated.
    fn common_parent(&self, rhs: &Self) -> Option<Self>;
}

/// Label for hierarchical multi-class classification.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Label<T: Clone + Eq + Hash> {
    // Inclusive class label
    Inclusive(Vec<T>),
    // Exclusive class label
    Exclusive(Vec<T>),
}

impl<T> Label<T>
    where T: Clone + Eq + Hash
{
    #[cfg_attr(feature="inline_it", inline)]
    pub fn path(&self) -> &Vec<T> {
        match *self {
            Label::Inclusive(ref path) |
            Label::Exclusive(ref path) => path,
        }
    }

    #[cfg_attr(feature="inline_it", inline)]
    pub fn len(&self) -> usize {
        self.path().len()
    }

    #[cfg_attr(feature="inline_it", inline)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[cfg_attr(feature="inline_it", inline)]
    fn common(&self, rhs: &Self) -> Option<Self> {
        let some = match (self, rhs) {
            (&Label::Inclusive(ref l), &Label::Inclusive(ref r)) => Some((true, l, r)),
            (&Label::Exclusive(ref l), &Label::Exclusive(ref r)) => Some((false, l, r)),
            _ => None,
        };
        if let Some((inclusive, l, r)) = some {
            let common_path: Vec<_> = l.iter()
                .zip(r.iter())
                .take_while(|&(l, r)| l == r)
                .map(|(v, _)| v.clone())
                .collect();
            if inclusive {
                Some(Label::Inclusive(common_path))
            } else {
                Some(Label::Exclusive(common_path))
            }
        } else {
            None
        }
    }
}

impl<T> BinaryLabelTrait for Label<T>
    where T: Clone + Eq + Hash
{
    #[cfg_attr(feature="inline_it", inline)]
    fn is_member_of(&self, rhs: &Self) -> bool {
        if self.len() < rhs.len() {
            return false;
        }
        let (l_inclusive, r_inclusive, l_path, r_path) = match (self, rhs) {
            (&Label::Inclusive(ref l), &Label::Inclusive(ref r)) => (true, true, l, r),
            (&Label::Exclusive(ref l), &Label::Exclusive(ref r)) => (false, false, l, r),
            (&Label::Inclusive(ref l), &Label::Exclusive(ref r)) => (true, false, l, r),
            (&Label::Exclusive(ref l), &Label::Inclusive(ref r)) => (false, true, l, r),
        };
        let equal_path = l_path
            .iter()
            .zip(r_path.iter())
            .fold(true, |flag, (l, r)| flag & (l == r));
        (l_inclusive != r_inclusive) ^ equal_path
    }
}

impl<T> MultiLabelTrait for Label<T> where T: Clone + Eq + Hash {}

impl<T> Trait for Label<T>
    where T: Clone + Eq + Hash
{
    #[cfg_attr(feature="inline_it", inline)]
    fn parent(&self) -> Option<Self> {
        match *self {
            Label::Inclusive(ref path) => {
                path[..]
                    .split_last()
                    .map(|(_, path)| Label::Inclusive(path.to_owned()))
            }
            Label::Exclusive(ref path) => {
                path[..]
                    .split_last()
                    .map(|(_, path)| Label::Exclusive(path.to_owned()))
            }
        }
    }

    #[cfg_attr(feature="inline_it", inline)]
    fn common_parent(&self, rhs: &Self) -> Option<Self> {
        if let Some(common) = self.common(rhs) {
            common.parent()
        } else {
            None
        }
    }

    #[cfg_attr(feature="inline_it", inline)]
    fn is_parent_of(&self, rhs: &Self) -> bool {
        if let Some(common) = self.common(rhs) {
            (*self == common) && (self != rhs)
        } else {
            false
        }
    }

    #[cfg_attr(feature="inline_it", inline)]
    fn is_child_of(&self, rhs: &Self) -> bool {
        rhs.is_parent_of(self)
    }
}

impl<T> Not for Label<T>
    where T: Clone + Eq + Hash
{
    type Output = Label<T>;
    #[cfg_attr(feature="inline_it", inline)]
    fn not(self) -> Label<T> {
        match self {
            Label::Inclusive(path) => Label::Exclusive(path),
            Label::Exclusive(path) => Label::Inclusive(path),
        }
    }
}

#[cfg(test)]
mod test {
    use expectest::prelude::*;

    use super::*;

    use label::binary::Trait as BinaryLabelTrait;

    #[test]
    fn path() {
        let path = vec![1, 2, 3];
        expect!(Label::Inclusive(path.clone()).path()).to(be_equal_to(&path));
        expect!(Label::Exclusive(path.clone()).path()).to(be_equal_to(&path));
    }

    #[test]
    fn len() {
        expect!((Label::Inclusive(vec![]) as Label<usize>).len()).to(be_equal_to(0));
        expect!((Label::Exclusive(vec![]) as Label<usize>).len()).to(be_equal_to(0));

        expect!(Label::Inclusive(vec![1]).len()).to(be_equal_to(1));
        expect!(Label::Exclusive(vec![1]).len()).to(be_equal_to(1));

        expect!(Label::Inclusive(vec![1, 2]).len()).to(be_equal_to(2));
        expect!(Label::Exclusive(vec![1, 2]).len()).to(be_equal_to(2));
    }

    #[test]
    fn is_empty() {
        expect!((Label::Inclusive(vec![]) as Label<usize>).is_empty()).to(be_true());
        expect!((Label::Exclusive(vec![]) as Label<usize>).is_empty()).to(be_true());

        expect!(Label::Inclusive(vec![1]).is_empty()).to(be_false());
        expect!(Label::Exclusive(vec![1]).is_empty()).to(be_false());

        expect!(Label::Inclusive(vec![1, 2]).is_empty()).to(be_false());
        expect!(Label::Exclusive(vec![1, 2]).is_empty()).to(be_false());
    }

    #[test]
    fn debug() {
        expect!(format!("{:?}", Label::Inclusive(vec![1, 2, 3])))
            .to(be_equal_to("Inclusive([1, 2, 3])"));
        expect!(format!("{:?}", Label::Exclusive(vec![1, 2, 3])))
            .to(be_equal_to("Exclusive([1, 2, 3])"));
    }

    #[test]
    fn is_member_of() {
        let first = Label::Inclusive(vec![1, 2]);
        let second = Label::Inclusive(vec![3, 4]);
        let third = Label::Inclusive(vec![1, 2, 3]);
        let not_first = !first.clone();
        let not_second = !second.clone();
        let not_third = !third.clone();

        // should be member of themselves:
        expect!(first.is_member_of(&first)).to(be_true());
        expect!(second.is_member_of(&second)).to(be_true());

        // should not be members of others:
        expect!(first.is_member_of(&second)).to(be_false());
        expect!(second.is_member_of(&first)).to(be_false());

        // should be member of themselves:
        expect!(not_first.is_member_of(&not_first)).to(be_true());
        expect!(not_second.is_member_of(&not_second)).to(be_true());

        // should not be members of inverse variants:
        expect!(not_first.is_member_of(&not_second)).to(be_false());
        expect!(not_second.is_member_of(&not_first)).to(be_false());

        // should be members of parents:
        expect!(third.is_member_of(&first)).to(be_true());

        // should not be members of inverse parents:
        expect!(third.is_member_of(&not_first)).to(be_false());

        // should not be members of children:
        expect!(first.is_member_of(&third)).to(be_false());
        expect!(first.is_member_of(&not_third)).to(be_false());
    }

    #[test]
    fn parent() {
        let first: Label<usize> = Label::Inclusive(vec![]);
        let second: Label<usize> = Label::Inclusive(vec![1]);
        let third: Label<usize> = Label::Inclusive(vec![1, 2]);

        expect!(third.parent()).to(be_equal_to(Some(second.clone())));
        expect!(second.parent()).to(be_equal_to(Some(first.clone())));
        expect!(first.parent()).to(be_equal_to(None));
    }

    #[test]
    fn common() {
        let first: Label<usize> = Label::Inclusive(vec![]);
        let second: Label<usize> = Label::Inclusive(vec![1]);
        let third: Label<usize> = Label::Inclusive(vec![1, 2]);
        let fourth: Label<usize> = Label::Inclusive(vec![1, 3]);
        let not_third: Label<usize> = Label::Exclusive(vec![1, 2]);

        // should have common with parents:
        expect!(third.common(&second)).to(be_equal_to(Some(second.clone())));

        // should have common with children:
        expect!(second.common(&third)).to(be_equal_to(Some(second.clone())));

        // should have common with neighbors:
        expect!(third.common(&fourth)).to(be_equal_to(Some(second.clone())));

        // should have common with empty label:
        expect!(second.common(&first)).to(be_equal_to(Some(first.clone())));

        // should not have common parents with inverse variants:
        expect!(third.common(&not_third)).to(be_equal_to(None));
    }

    #[test]
    fn common_parent() {
        let first: Label<usize> = Label::Inclusive(vec![]);
        let second: Label<usize> = Label::Inclusive(vec![1]);
        let third: Label<usize> = Label::Inclusive(vec![1, 2]);
        let fourth: Label<usize> = Label::Inclusive(vec![1, 3]);
        let not_third: Label<usize> = Label::Exclusive(vec![1, 2]);

        // should have common parent with parents:
        expect!(third.common_parent(&second)).to(be_equal_to(Some(first.clone())));

        // should have common parent with children:
        expect!(second.common_parent(&third)).to(be_equal_to(Some(first.clone())));

        // should have common parent with neighbors:
        expect!(third.common_parent(&fourth)).to(be_equal_to(Some(first.clone())));

        // should not have common parent with empty label:
        expect!(second.common_parent(&first)).to(be_equal_to(None));

        // should not have common parents with inverse variants:
        expect!(third.common_parent(&not_third)).to(be_equal_to(None));
    }

    #[test]
    fn is_parent_of() {
        let first: Label<usize> = Label::Inclusive(vec![]);
        let second: Label<usize> = Label::Inclusive(vec![1]);
        let third: Label<usize> = Label::Inclusive(vec![1, 2]);
        let fourth: Label<usize> = Label::Inclusive(vec![1, 3]);
        let not_third: Label<usize> = Label::Exclusive(vec![1, 2]);

        // should not be parent of itself:
        expect!(second.is_parent_of(&second)).to(be_false());

        // neither should should empty label be parent of itself:
        expect!(first.is_parent_of(&first)).to(be_false());

        // should be parent of children:
        expect!(second.is_parent_of(&third)).to(be_true());

        // should not be parent of parent:
        expect!(third.is_parent_of(&second)).to(be_false());

        // should not be parent of neighbors:
        expect!(third.is_parent_of(&fourth)).to(be_false());

        // should not be parent of empty label:
        expect!(second.is_parent_of(&first)).to(be_false());

        // empty label should be parent of any other:
        expect!(first.is_parent_of(&second)).to(be_true());

        // should not be parents of inverse variants:
        expect!(second.is_parent_of(&not_third)).to(be_false());
    }

    #[test]
    fn not() {
        let first = Label::Inclusive(vec![1, 2]);
        let second = Label::Inclusive(vec![3, 4]);
        let not_first = !first.clone();
        let not_second = !second.clone();

        // should be member of others' exlusive variants:
        expect!(first.is_member_of(&not_second)).to(be_true());
        expect!(second.is_member_of(&not_first)).to(be_true());

        // should not be members of inverse variants:
        expect!(first.is_member_of(&not_first)).to(be_false());
        expect!(second.is_member_of(&not_second)).to(be_false());

        // should not be equal to their exlusive variants:
        expect!(first == not_first).to(be_false());
        expect!(second == not_second).to(be_false());

        // should be equal to their double-exlusive variants:
        expect!(first == !not_first).to(be_true());
        expect!(second == !not_second).to(be_true());
    }
}
