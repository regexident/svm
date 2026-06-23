// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Labels for hierarchical multi-class classification.

use std::hash::Hash;
use std::ops::Not;

use crate::label::binary::BinaryLabel;
use crate::label::multi::MultiLabel;

/// A trait for hierarchical multi-class training labels.
pub trait TreeLabel: BinaryLabel {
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
pub enum TreeClassLabel<T: Clone + Eq + Hash> {
    // Inclusive class label
    Inclusive(Vec<T>),
    // Exclusive class label
    Exclusive(Vec<T>),
}

impl<T> TreeClassLabel<T>
where
    T: Clone + Eq + Hash,
{
    pub fn path(&self) -> &Vec<T> {
        match *self {
            TreeClassLabel::Inclusive(ref path) | TreeClassLabel::Exclusive(ref path) => path,
        }
    }

    pub fn len(&self) -> usize {
        self.path().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn common(&self, rhs: &Self) -> Option<Self> {
        let some = match (self, rhs) {
            (TreeClassLabel::Inclusive(l), TreeClassLabel::Inclusive(r)) => Some((true, l, r)),
            (TreeClassLabel::Exclusive(l), TreeClassLabel::Exclusive(r)) => Some((false, l, r)),
            _ => None,
        };
        if let Some((inclusive, l, r)) = some {
            let common_path: Vec<_> = l
                .iter()
                .zip(r.iter())
                .take_while(|&(l, r)| l == r)
                .map(|(v, _)| v.clone())
                .collect();
            if inclusive {
                Some(TreeClassLabel::Inclusive(common_path))
            } else {
                Some(TreeClassLabel::Exclusive(common_path))
            }
        } else {
            None
        }
    }
}

impl<T> BinaryLabel for TreeClassLabel<T>
where
    T: Clone + Eq + Hash,
{
    fn is_member_of(&self, rhs: &Self) -> bool {
        if self.len() < rhs.len() {
            return false;
        }
        let (l_inclusive, r_inclusive, l_path, r_path) = match (self, rhs) {
            (TreeClassLabel::Inclusive(l), TreeClassLabel::Inclusive(r)) => (true, true, l, r),
            (TreeClassLabel::Exclusive(l), TreeClassLabel::Exclusive(r)) => (false, false, l, r),
            (TreeClassLabel::Inclusive(l), TreeClassLabel::Exclusive(r)) => (true, false, l, r),
            (TreeClassLabel::Exclusive(l), TreeClassLabel::Inclusive(r)) => (false, true, l, r),
        };
        let equal_path = l_path
            .iter()
            .zip(r_path.iter())
            .fold(true, |flag, (l, r)| flag & (l == r));
        (l_inclusive != r_inclusive) ^ equal_path
    }
}

impl<T> MultiLabel for TreeClassLabel<T> where T: Clone + Eq + Hash {}

impl<T> TreeLabel for TreeClassLabel<T>
where
    T: Clone + Eq + Hash,
{
    fn parent(&self) -> Option<Self> {
        match *self {
            TreeClassLabel::Inclusive(ref path) => path[..]
                .split_last()
                .map(|(_, path)| TreeClassLabel::Inclusive(path.to_owned())),
            TreeClassLabel::Exclusive(ref path) => path[..]
                .split_last()
                .map(|(_, path)| TreeClassLabel::Exclusive(path.to_owned())),
        }
    }

    fn common_parent(&self, rhs: &Self) -> Option<Self> {
        if let Some(common) = self.common(rhs) {
            common.parent()
        } else {
            None
        }
    }

    fn is_parent_of(&self, rhs: &Self) -> bool {
        if let Some(common) = self.common(rhs) {
            (*self == common) && (self != rhs)
        } else {
            false
        }
    }

    fn is_child_of(&self, rhs: &Self) -> bool {
        rhs.is_parent_of(self)
    }
}

impl<T> Not for TreeClassLabel<T>
where
    T: Clone + Eq + Hash,
{
    type Output = TreeClassLabel<T>;
    fn not(self) -> TreeClassLabel<T> {
        match self {
            TreeClassLabel::Inclusive(path) => TreeClassLabel::Exclusive(path),
            TreeClassLabel::Exclusive(path) => TreeClassLabel::Inclusive(path),
        }
    }
}

#[cfg(test)]
mod test {
    use expectest::prelude::*;

    use super::*;

    use crate::label::binary::BinaryLabel;

    #[test]
    fn path() {
        let path = vec![1, 2, 3];
        expect!(TreeClassLabel::Inclusive(path.clone()).path()).to(be_equal_to(&path));
        expect!(TreeClassLabel::Exclusive(path.clone()).path()).to(be_equal_to(&path));
    }

    #[test]
    fn len() {
        expect!((TreeClassLabel::Inclusive(vec![]) as TreeClassLabel<usize>).len())
            .to(be_equal_to(0));
        expect!((TreeClassLabel::Exclusive(vec![]) as TreeClassLabel<usize>).len())
            .to(be_equal_to(0));

        expect!(TreeClassLabel::Inclusive(vec![1]).len()).to(be_equal_to(1));
        expect!(TreeClassLabel::Exclusive(vec![1]).len()).to(be_equal_to(1));

        expect!(TreeClassLabel::Inclusive(vec![1, 2]).len()).to(be_equal_to(2));
        expect!(TreeClassLabel::Exclusive(vec![1, 2]).len()).to(be_equal_to(2));
    }

    #[test]
    fn is_empty() {
        expect!((TreeClassLabel::Inclusive(vec![]) as TreeClassLabel<usize>).is_empty())
            .to(be_true());
        expect!((TreeClassLabel::Exclusive(vec![]) as TreeClassLabel<usize>).is_empty())
            .to(be_true());

        expect!(TreeClassLabel::Inclusive(vec![1]).is_empty()).to(be_false());
        expect!(TreeClassLabel::Exclusive(vec![1]).is_empty()).to(be_false());

        expect!(TreeClassLabel::Inclusive(vec![1, 2]).is_empty()).to(be_false());
        expect!(TreeClassLabel::Exclusive(vec![1, 2]).is_empty()).to(be_false());
    }

    #[test]
    fn debug() {
        expect!(format!("{:?}", TreeClassLabel::Inclusive(vec![1, 2, 3])))
            .to(be_equal_to("Inclusive([1, 2, 3])"));
        expect!(format!("{:?}", TreeClassLabel::Exclusive(vec![1, 2, 3])))
            .to(be_equal_to("Exclusive([1, 2, 3])"));
    }

    #[test]
    fn is_member_of() {
        let first = TreeClassLabel::Inclusive(vec![1, 2]);
        let second = TreeClassLabel::Inclusive(vec![3, 4]);
        let third = TreeClassLabel::Inclusive(vec![1, 2, 3]);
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
        let first: TreeClassLabel<usize> = TreeClassLabel::Inclusive(vec![]);
        let second: TreeClassLabel<usize> = TreeClassLabel::Inclusive(vec![1]);
        let third: TreeClassLabel<usize> = TreeClassLabel::Inclusive(vec![1, 2]);

        expect!(third.parent()).to(be_equal_to(Some(second.clone())));
        expect!(second.parent()).to(be_equal_to(Some(first.clone())));
        expect!(first.parent()).to(be_equal_to(None));
    }

    #[test]
    fn common() {
        let first: TreeClassLabel<usize> = TreeClassLabel::Inclusive(vec![]);
        let second: TreeClassLabel<usize> = TreeClassLabel::Inclusive(vec![1]);
        let third: TreeClassLabel<usize> = TreeClassLabel::Inclusive(vec![1, 2]);
        let fourth: TreeClassLabel<usize> = TreeClassLabel::Inclusive(vec![1, 3]);
        let not_third: TreeClassLabel<usize> = TreeClassLabel::Exclusive(vec![1, 2]);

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
        let first: TreeClassLabel<usize> = TreeClassLabel::Inclusive(vec![]);
        let second: TreeClassLabel<usize> = TreeClassLabel::Inclusive(vec![1]);
        let third: TreeClassLabel<usize> = TreeClassLabel::Inclusive(vec![1, 2]);
        let fourth: TreeClassLabel<usize> = TreeClassLabel::Inclusive(vec![1, 3]);
        let not_third: TreeClassLabel<usize> = TreeClassLabel::Exclusive(vec![1, 2]);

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
        let first: TreeClassLabel<usize> = TreeClassLabel::Inclusive(vec![]);
        let second: TreeClassLabel<usize> = TreeClassLabel::Inclusive(vec![1]);
        let third: TreeClassLabel<usize> = TreeClassLabel::Inclusive(vec![1, 2]);
        let fourth: TreeClassLabel<usize> = TreeClassLabel::Inclusive(vec![1, 3]);
        let not_third: TreeClassLabel<usize> = TreeClassLabel::Exclusive(vec![1, 2]);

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
        let first = TreeClassLabel::Inclusive(vec![1, 2]);
        let second = TreeClassLabel::Inclusive(vec![3, 4]);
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
