use std::time::Duration;

use serde::{Deserialize, Serialize};

const ONE_PPM: u32 = 1_000_000;

const FASTER_PPM: u32 = 970_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Comparison {
    pub median_ppm: u32,
    pub lower_quartile_ppm: u32,
    pub upper_quartile_ppm: u32,
    pub together: bool,
}

impl Comparison {
    #[must_use]
    pub fn of(baseline: &[Duration], candidate: &[Duration]) -> Option<Self> {
        let mut ratios = baseline
            .iter()
            .zip(candidate)
            .filter(|(baseline, _)| !baseline.is_zero())
            .map(|(baseline, candidate)| {
                let ratio = candidate.as_secs_f64() / baseline.as_secs_f64();
                ppm(ratio)
            })
            .collect::<Vec<_>>();
        ratios.sort_unstable();
        let at = |quarters: usize| ratios.get((ratios.len().checked_sub(1)?) * quarters / 4);
        Some(Self {
            median_ppm: *at(2)?,
            lower_quartile_ppm: *at(1)?,
            upper_quartile_ppm: *at(3)?,
            together: true,
        })
    }

    #[must_use]
    pub fn of_alternating(baseline: &[Duration], candidate: &[Duration]) -> Option<Self> {
        // Going first has a cost of its own, which a single round would count against one side, so rounds are read two at a time.
        let pairs = |times: &[Duration]| {
            times
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| pair.iter().sum())
                .collect::<Vec<Duration>>()
        };
        Self::of(&pairs(baseline), &pairs(candidate))
    }

    #[must_use]
    pub fn across(pairs: &[Self]) -> Option<Self> {
        // One instance of a plan can stay a few percent from another of the same plan for as long as it lives, which no number of rounds averages out, so the widest pair either way stands for the quartiles and `wins` asks that every pair agrees.
        let mut medians = pairs.iter().map(|pair| pair.median_ppm).collect::<Vec<_>>();
        medians.sort_unstable();
        Some(Self {
            median_ppm: *medians.get(medians.len().checked_sub(1)? / 2)?,
            lower_quartile_ppm: *medians.first()?,
            upper_quartile_ppm: *medians.last()?,
            together: pairs.iter().all(|pair| pair.together),
        })
    }

    #[must_use]
    pub const fn wins(&self) -> bool {
        // Noise that widens the rounds can carry the median of a smaller win past the margin, so the upper quartile must clear it.
        self.upper_quartile_ppm < FASTER_PPM
    }

    #[must_use]
    pub fn inverted(&self) -> Self {
        let inverse = |ppm: u32| {
            let ratio = f64::from(ONE_PPM) / f64::from(ppm.max(1));
            self::ppm(ratio)
        };
        Self {
            median_ppm: inverse(self.median_ppm),
            lower_quartile_ppm: inverse(self.upper_quartile_ppm),
            upper_quartile_ppm: inverse(self.lower_quartile_ppm),
            together: self.together,
        }
    }

    #[must_use]
    pub fn loses(&self) -> bool {
        let needed = f64::from(ONE_PPM) / f64::from(FASTER_PPM);
        f64::from(self.median_ppm) > f64::from(ONE_PPM) * needed
            && self.lower_quartile_ppm > ONE_PPM
    }
}

#[must_use]
pub fn change(ppm: u32) -> f64 {
    f64::from(ppm) / f64::from(ONE_PPM) - 1.0
}

fn ppm(ratio: f64) -> u32 {
    (ratio * f64::from(ONE_PPM)).round() as u32
}
