//! Adds up what the blocks of every part returned for each job of the leaves.

/// `per` numbers for each of `jobs`. Every part has the job of each of its units, and `per` numbers from every
/// one. The units of a job are taken in the order of the parts, then of their blocks: the first one is copied and
/// later ones are added with `add`, which gets the place of the number among the `per`. Any part may lack units of
/// a job. A job without any unit has zeros.
pub(super) fn fold(
    jobs: usize,
    per: usize,
    parts: &[(Vec<u32>, Vec<f64>)],
    add: impl Fn(usize, f64, f64) -> f64,
) -> Vec<f64> {
    let mut all = vec![0.0; jobs * per];
    let mut begun = vec![false; jobs];
    for (units, numbers) in parts {
        for (&job, numbers) in units.iter().zip(numbers.chunks_exact(per)) {
            let job = job as usize;
            let all = &mut all[job * per..][..per];
            if !std::mem::replace(&mut begun[job], true) {
                all.copy_from_slice(numbers);
                continue;
            }
            for (k, (all, &number)) in all.iter_mut().zip(numbers).enumerate() {
                *all = add(k, *all, number);
            }
        }
    }
    all
}

#[cfg(test)]
mod tests {
    use super::fold;

    fn sum(_: usize, a: f64, b: f64) -> f64 {
        a + b
    }

    #[test]
    fn the_units_of_a_job_are_added_in_the_order_of_the_parts() {
        let parts = [
            (vec![0, 0, 1], vec![1e16, 1.0, 2.0]),
            (vec![0, 1], vec![-1e16, 3.0]),
        ];
        // Any other order would keep the 1.
        assert_eq!(fold(2, 1, &parts, sum), [(1e16 + 1.0) - 1e16, 5.0]);
    }

    #[test]
    fn a_job_may_lack_units_in_some_parts() {
        let parts = [
            (vec![1], vec![1.0, 2.0]),
            (vec![0, 2], vec![3.0, 4.0, 5.0, 6.0]),
            (vec![1, 2], vec![7.0, 8.0, 9.0, 10.0]),
        ];
        assert_eq!(fold(3, 2, &parts, sum), [3.0, 4.0, 8.0, 10.0, 14.0, 16.0]);
    }

    #[test]
    fn a_part_without_units_adds_nothing() {
        let some = (vec![0, 1], vec![-1.0, -2.0]);
        let parts = [(vec![], vec![]), some.clone(), (vec![], vec![])];
        assert_eq!(fold(2, 1, &parts, sum), some.1);
    }

    #[test]
    fn the_first_unit_is_copied_and_not_added_to_zero() {
        let parts = [(vec![], vec![]), (vec![0, 0], vec![-5.0, -7.0])];
        let largest = |_, a: f64, b: f64| a.max(b);
        assert_eq!(fold(1, 1, &parts, largest), [-5.0]);
    }

    #[test]
    fn the_rule_may_depend_on_the_place_of_a_number() {
        let parts = [(vec![0], vec![1.0, 1.0]), (vec![0], vec![4.0, 4.0])];
        let add = |k: usize, a: f64, b: f64| if k == 0 { a.max(b) } else { a + b };
        assert_eq!(fold(1, 2, &parts, add), [4.0, 5.0]);
    }
}
