//! Where the rows of a leaf are in every part. Parts are in the order of the windows, and moving rows keeps their
//! order, so a leaf has the rows between two cuts in every part.

use std::collections::BTreeMap;
use std::ops::Range;

pub(super) struct Cuts {
    /// For a position among all rows, how many of the rows before it every part has.
    at: BTreeMap<usize, Vec<usize>>,
}

impl Cuts {
    /// Of one leaf, which has this many rows in every part.
    pub fn new(rows: &[usize]) -> Self {
        let ends = [(0, vec![0; rows.len()]), (rows.iter().sum(), rows.to_vec())];
        Self {
            at: BTreeMap::from(ends),
        }
    }

    /// The rows that every part has of the leaf with these rows among all, or None if a cut is missing.
    pub fn rows(&self, global: &Range<usize>) -> Option<Vec<Range<usize>>> {
        let (start, end) = (self.at.get(&global.start)?, self.at.get(&global.end)?);
        Some(start.iter().zip(end).map(|(&s, &e)| s..e).collect())
    }

    /// Splits that leaf after the first `left[k]` of its rows in every part `k`, and returns where that is among
    /// all rows. None if a cut is missing.
    pub fn divide(&mut self, global: &Range<usize>, left: &[usize]) -> Option<usize> {
        let rows = self.rows(global)?;
        let middle: Vec<usize> = rows.iter().zip(left).map(|(r, &l)| r.start + l).collect();
        let at = middle.iter().sum();
        self.at.insert(at, middle);
        Some(at)
    }
}

#[cfg(test)]
mod tests {
    use std::ops::Range;

    use super::Cuts;

    /// The rows of every part, which together are as many as those of the leaf.
    fn rows(cuts: &Cuts, global: Range<usize>) -> Vec<Range<usize>> {
        let parts = cuts.rows(&global).expect("both cuts are there");
        assert_eq!(
            parts.iter().map(ExactSizeIterator::len).sum::<usize>(),
            global.len()
        );
        parts
    }

    #[test]
    fn the_whole_is_all_rows_of_every_part() {
        let cuts = Cuts::new(&[4, 2, 5]);
        assert_eq!(rows(&cuts, 0..11), [0..4, 0..2, 0..5]);
    }

    #[test]
    fn the_left_child_takes_the_first_rows_of_the_leaf_in_every_part() {
        let mut cuts = Cuts::new(&[4, 2, 5]);
        assert_eq!(cuts.divide(&(0..11), &[1, 2, 3]), Some(6));
        assert_eq!(rows(&cuts, 0..6), [0..1, 0..2, 0..3]);
        assert_eq!(rows(&cuts, 6..11), [1..4, 2..2, 3..5]);
        assert_eq!(rows(&cuts, 0..11), [0..4, 0..2, 0..5]);
    }

    #[test]
    fn children_are_divided_in_turn_without_moving_other_leaves() {
        let mut cuts = Cuts::new(&[6, 5]);
        assert_eq!(cuts.divide(&(0..11), &[4, 2]), Some(6));
        // The right child, which does not start at 0.
        assert_eq!(cuts.divide(&(6..11), &[1, 2]), Some(9));
        assert_eq!(rows(&cuts, 6..9), [4..5, 2..4]);
        assert_eq!(rows(&cuts, 9..11), [5..6, 4..5]);
        assert_eq!(rows(&cuts, 0..6), [0..4, 0..2]);
        // Then the left one, and a child of a child.
        assert_eq!(cuts.divide(&(0..6), &[1, 1]), Some(2));
        assert_eq!(cuts.divide(&(2..6), &[2, 0]), Some(4));
        assert_eq!(rows(&cuts, 0..2), [0..1, 0..1]);
        assert_eq!(rows(&cuts, 2..4), [1..3, 1..1]);
        assert_eq!(rows(&cuts, 4..6), [3..4, 1..2]);
        assert_eq!(rows(&cuts, 6..9), [4..5, 2..4]);
        assert_eq!(rows(&cuts, 9..11), [5..6, 4..5]);
        // Cuts of earlier leaves stay.
        assert_eq!(rows(&cuts, 0..6), [0..4, 0..2]);
        assert_eq!(rows(&cuts, 6..11), [4..6, 2..5]);
    }

    #[test]
    fn a_part_without_any_rows_stays_empty() {
        let mut cuts = Cuts::new(&[4, 0, 5]);
        assert_eq!(rows(&cuts, 0..9), [0..4, 0..0, 0..5]);
        assert_eq!(cuts.divide(&(0..9), &[1, 0, 3]), Some(4));
        assert_eq!(rows(&cuts, 0..4), [0..1, 0..0, 0..3]);
        assert_eq!(rows(&cuts, 4..9), [1..4, 0..0, 3..5]);
        assert_eq!(cuts.divide(&(4..9), &[2, 0, 1]), Some(7));
        assert_eq!(rows(&cuts, 4..7), [1..3, 0..0, 3..4]);
        assert_eq!(rows(&cuts, 7..9), [3..4, 0..0, 4..5]);
    }

    #[test]
    fn a_part_can_have_no_rows_of_a_leaf() {
        let mut cuts = Cuts::new(&[3, 4]);
        // All of the left child is in the second part, and all of the right one in the first.
        assert_eq!(cuts.divide(&(0..7), &[0, 4]), Some(4));
        assert_eq!(rows(&cuts, 0..4), [0..0, 0..4]);
        assert_eq!(rows(&cuts, 4..7), [0..3, 4..4]);
        assert_eq!(cuts.divide(&(0..4), &[0, 1]), Some(1));
        assert_eq!(rows(&cuts, 0..1), [0..0, 0..1]);
        assert_eq!(rows(&cuts, 1..4), [0..0, 1..4]);
        assert_eq!(cuts.divide(&(4..7), &[2, 0]), Some(6));
        assert_eq!(rows(&cuts, 4..6), [0..2, 4..4]);
        assert_eq!(rows(&cuts, 6..7), [2..3, 4..4]);
    }

    #[test]
    fn all_rows_going_left_leaves_the_right_child_empty() {
        let mut cuts = Cuts::new(&[5, 4]);
        assert_eq!(cuts.divide(&(0..9), &[2, 1]), Some(3));
        assert_eq!(cuts.divide(&(0..3), &[2, 1]), Some(3));
        assert_eq!(rows(&cuts, 0..3), [0..2, 0..1]);
        assert_eq!(rows(&cuts, 3..3), [2..2, 1..1]);
        assert_eq!(rows(&cuts, 3..9), [2..5, 1..4]);
    }

    #[test]
    fn no_rows_going_left_leaves_the_left_child_empty() {
        let mut cuts = Cuts::new(&[5, 4]);
        assert_eq!(cuts.divide(&(0..9), &[2, 1]), Some(3));
        assert_eq!(cuts.divide(&(3..9), &[0, 0]), Some(3));
        assert_eq!(rows(&cuts, 3..3), [2..2, 1..1]);
        assert_eq!(rows(&cuts, 3..9), [2..5, 1..4]);
        assert_eq!(rows(&cuts, 0..3), [0..2, 0..1]);
    }

    #[test]
    fn a_range_with_a_missing_cut_has_no_rows() {
        let cuts = Cuts::new(&[3, 4]);
        assert_eq!(cuts.rows(&(0..3)), None);
        assert_eq!(cuts.rows(&(3..7)), None);
        assert_eq!(cuts.rows(&(2..5)), None);
        assert_eq!(cuts.rows(&(0..8)), None);
    }

    #[test]
    fn a_leaf_with_a_missing_cut_is_not_divided() {
        let mut cuts = Cuts::new(&[3, 4]);
        // The end is missing, then the start, then both.
        assert_eq!(cuts.divide(&(0..5), &[1, 1]), None);
        assert_eq!(cuts.divide(&(2..7), &[1, 2]), None);
        assert_eq!(cuts.divide(&(1..6), &[1, 1]), None);
        // No middle cut was added.
        assert_eq!(cuts.rows(&(0..2)), None);
        assert_eq!(cuts.rows(&(0..5)), None);
        assert_eq!(cuts.rows(&(0..3)), None);
        assert_eq!(rows(&cuts, 0..7), [0..3, 0..4]);
    }
}
