// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Labels for multi-class classification.

use std::hash::Hash;
use std::ops::Not;

use crate::label::binary::BinaryLabel;

/// A trait for multi-class training labels.
pub trait MultiLabel: BinaryLabel {}

/// Label for multi-class classification.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum MultiClassLabel<T: Clone + Eq> {
    // Inclusive class label
    Inclusive(T),
    // Exclusive class label
    Exclusive(T),
}

impl<T> BinaryLabel for MultiClassLabel<T>
where
    T: Clone + Eq + Hash,
{
    fn is_member_of(&self, rhs: &Self) -> bool {
        match (self, rhs) {
            (&MultiClassLabel::Inclusive(ref l), &MultiClassLabel::Inclusive(ref r))
            | (&MultiClassLabel::Exclusive(ref l), &MultiClassLabel::Exclusive(ref r)) => l == r,
            (&MultiClassLabel::Inclusive(ref l), &MultiClassLabel::Exclusive(ref r))
            | (&MultiClassLabel::Exclusive(ref l), &MultiClassLabel::Inclusive(ref r)) => l != r,
        }
    }
}

impl<T> MultiLabel for MultiClassLabel<T> where T: BinaryLabel {}

impl<T> PartialOrd for MultiClassLabel<T>
where
    T: Clone + Eq + Ord,
{
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl<T> Ord for MultiClassLabel<T>
where
    T: Clone + Eq + Ord,
{
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        match (self, other) {
            (MultiClassLabel::Inclusive(a), MultiClassLabel::Inclusive(b)) => a.cmp(b),
            (MultiClassLabel::Exclusive(a), MultiClassLabel::Exclusive(b)) => a.cmp(b),
            (MultiClassLabel::Inclusive(_), MultiClassLabel::Exclusive(_)) => {
                std::cmp::Ordering::Less
            }
            (MultiClassLabel::Exclusive(_), MultiClassLabel::Inclusive(_)) => {
                std::cmp::Ordering::Greater
            }
        }
    }
}

impl<T> Not for MultiClassLabel<T>
where
    T: Clone + Eq + Hash,
{
    type Output = MultiClassLabel<T>;
    fn not(self) -> MultiClassLabel<T> {
        match self {
            MultiClassLabel::Inclusive(value) => MultiClassLabel::Exclusive(value),
            MultiClassLabel::Exclusive(value) => MultiClassLabel::Inclusive(value),
        }
    }
}

#[cfg(test)]
mod test {
    use expectest::prelude::*;

    use super::*;

    use crate::label::binary::BinaryLabel;

    #[test]
    fn debug() {
        expect!(format!("{:?}", MultiClassLabel::Inclusive(42))).to(be_equal_to("Inclusive(42)"));
        expect!(format!("{:?}", MultiClassLabel::Exclusive(42))).to(be_equal_to("Exclusive(42)"));
    }

    #[test]
    fn is_member_of() {
        let first = MultiClassLabel::Inclusive(12);
        let second = MultiClassLabel::Inclusive(34);
        let not_first = !first.clone();
        let not_second = !second.clone();

        // should be member of themselves:
        expect!(first.is_member_of(&first)).to(be_true());
        expect!(second.is_member_of(&second)).to(be_true());

        // should not be members of others:
        expect!(first.is_member_of(&second)).to(be_false());
        expect!(second.is_member_of(&first)).to(be_false());

        // should be member of themselves:
        expect!(not_first.is_member_of(&not_first)).to(be_true());
        expect!(not_second.is_member_of(&not_second)).to(be_true());

        // should not be members of others:
        expect!(not_first.is_member_of(&not_second)).to(be_false());
        expect!(not_second.is_member_of(&not_first)).to(be_false());
    }

    #[test]
    fn not() {
        let first = MultiClassLabel::Inclusive(12);
        let second = MultiClassLabel::Inclusive(34);
        let not_first = !first.clone();
        let not_second = !second.clone();

        // should not be equal to their exlusive variants:
        expect!(first == not_first).to(be_false());
        expect!(second == not_second).to(be_false());

        // should be member of others' exlusive variants:
        expect!(first.is_member_of(&not_second)).to(be_true());
        expect!(second.is_member_of(&not_first)).to(be_true());

        // should not be members of inverse variants:
        expect!(first.is_member_of(&not_first)).to(be_false());
        expect!(second.is_member_of(&not_second)).to(be_false());
    }
}
