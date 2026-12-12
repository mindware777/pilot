//! Background work for a frame loop: no async runtime, just a thread and a channel.
//!
//! ```no_run
//! let mut task = pilot::task::spawn(|| 6 * 7);
//! // each frame:
//! if let Some(answer) = task.poll() { assert_eq!(answer, 42); }
//! ```

use std::sync::mpsc::{self, Receiver, TryRecvError};

/// The result of [`spawn`], polled once per frame.
pub struct Task<T> {
    rx: Receiver<T>,
    done: bool,
}

/// Runs `f` on a new thread.
pub fn spawn<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> Task<T> {
    let (tx, rx) = mpsc::channel();
    let spawned = std::thread::Builder::new().name("pilot-task".into()).spawn(move || {
        let _ = tx.send(f());
    });
    if let Err(e) = spawned {
        error!("failed to spawn task thread: {e}");
    }
    Task { rx, done: false }
}

impl<T> Task<T> {
    /// The result, once (later calls return `None`). Also `None` while running, or if the task
    /// panicked (see [`is_finished`](Self::is_finished)).
    pub fn poll(&mut self) -> Option<T> {
        if self.done {
            return None;
        }
        match self.rx.try_recv() {
            Ok(v) => {
                self.done = true;
                Some(v)
            }
            Err(TryRecvError::Disconnected) => {
                self.done = true;
                None
            }
            Err(TryRecvError::Empty) => None,
        }
    }

    /// The result has been taken, or the task died without producing one.
    pub fn is_finished(&self) -> bool {
        self.done
    }
}
