//! Closing the window ends the backend and with it a running job. The page is asked what
//! still runs and shows the question in the app's language. Nothing here can keep the
//! window open for good: a page that does not answer, or a second click on X, closes it.

use std::sync::Mutex;
use std::time::{Duration, Instant};

/// How long the page has to answer at all.
pub const PAGE_ANSWER: Duration = Duration::from_secs(2);
/// A double click on X is one click: the second must not close what the first asks about.
const DOUBLE_CLICK: Duration = Duration::from_millis(700);

#[derive(Debug, PartialEq)]
pub enum Click {
    /// Ask the page; the number names this question.
    Ask(u64),
    /// Part of the same click: neither ask again nor close.
    Same,
    /// The question is already open: the user means it.
    Close,
}

#[derive(Default)]
struct Asked {
    since: Option<Instant>,
    answered: bool,
    number: u64,
}

#[derive(Default)]
pub struct CloseGuard(Mutex<Asked>);

impl CloseGuard {
    pub fn click(&self, now: Instant) -> Click {
        let mut asked = self.0.lock().unwrap();
        match asked.since {
            Some(at) if now.duration_since(at) < DOUBLE_CLICK => Click::Same,
            Some(_) => Click::Close,
            None => {
                asked.number += 1;
                asked.since = Some(now);
                asked.answered = false;
                Click::Ask(asked.number)
            }
        }
    }

    /// The page shows the question.
    pub fn shown(&self, number: u64) {
        let mut asked = self.0.lock().unwrap();
        if asked.number == number {
            asked.answered = true;
        }
    }

    /// The user wants to go on: the next click on X asks again.
    pub fn keep(&self, number: u64) {
        let mut asked = self.0.lock().unwrap();
        if asked.number == number {
            asked.since = None;
        }
    }

    /// Whether the page never answered this question.
    pub fn silent(&self, number: u64) -> bool {
        let asked = self.0.lock().unwrap();
        asked.number == number && asked.since.is_some() && !asked.answered
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_second_click_closes_but_a_double_click_does_not() {
        let guard = CloseGuard::default();
        let start = Instant::now();
        assert_eq!(guard.click(start), Click::Ask(1));
        assert_eq!(guard.click(start + Duration::from_millis(200)), Click::Same);
        guard.shown(1);
        assert_eq!(guard.click(start + Duration::from_secs(1)), Click::Close);
    }

    #[test]
    fn a_silent_page_is_noticed_and_an_answer_ends_the_question() {
        let guard = CloseGuard::default();
        let start = Instant::now();
        assert_eq!(guard.click(start), Click::Ask(1));
        assert!(guard.silent(1));
        guard.shown(1);
        assert!(!guard.silent(1));
        guard.keep(1);
        assert_eq!(guard.click(start), Click::Ask(2));
        // A late answer to the first question changes nothing about the second.
        guard.shown(1);
        guard.keep(1);
        assert!(guard.silent(2));
        guard.keep(2);
        assert!(!guard.silent(2));
    }
}
